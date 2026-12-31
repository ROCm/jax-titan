#include "csrc/selene_rt/agent.h"

#include <dirent.h>
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <sys/epoll.h>
#include <sys/prctl.h>
#include <sys/signalfd.h>
#include <sys/socket.h>
#include <sys/syscall.h>
#include <sys/timerfd.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <initializer_list>
#include <iterator>
#include <optional>
#include <utility>

#include "csrc/selene_rt/frame.h"
#include "csrc/selene_rt/json.h"

// The glibc of Bazel's sysroot (2.27) predates pidfd_open, which is 434 on
// x86-64 and AArch64. On a kernel without it the agent reaps on SIGCHLD alone.
#ifndef SYS_pidfd_open
#define SYS_pidfd_open 434
#endif

namespace selene_rt {
namespace {

constexpr size_t kReadBytes = 1 << 16;
// Output the driver has not read. Past it the agent stops reading the trainer's
// records, and the trainer's sender replaces routine ones instead.
constexpr size_t kMaxQueueBytes = 1 << 20;
// After the grace period, how long the agent goes on killing what the trainer
// left before it reports that a process is left.
constexpr int64_t kKillMs = 5000;
// How often the agent looks again for what the trainer left.
constexpr int64_t kPollMs = 50;
// How long the agent waits for the driver to take its last records. A driver
// that is gone closes the stream, which ends the wait at once.
constexpr int64_t kFlushMs = 30000;
// The longest text of a fault the agent reports.
constexpr size_t kMaxWhy = 1024;

int64_t clock_ns(clockid_t clock) {
  timespec ts;
  clock_gettime(clock, &ts);
  return int64_t{ts.tv_sec} * 1000000000 + ts.tv_nsec;
}

int64_t monotonic_ms() { return clock_ns(CLOCK_MONOTONIC) / 1000000; }

std::string errno_text(int error) { return std::strerror(error); }

class Fd {
 public:
  Fd() = default;
  explicit Fd(int fd) : fd_(fd) {}
  Fd(const Fd&) = delete;
  Fd& operator=(const Fd&) = delete;
  Fd(Fd&& other) noexcept : fd_(std::exchange(other.fd_, -1)) {}
  Fd& operator=(Fd&& other) noexcept {
    reset(std::exchange(other.fd_, -1));
    return *this;
  }
  ~Fd() { reset(); }

  int get() const { return fd_; }
  explicit operator bool() const { return fd_ >= 0; }
  void reset(int fd = -1) {
    if (fd_ >= 0) ::close(fd_);
    fd_ = fd;
  }

 private:
  int fd_ = -1;
};

// A member of a JSON object, whose value is JSON text.
struct Member {
  const char* name;
  std::string value;
};

std::string object(std::initializer_list<Member> members) {
  std::string out = "{";
  for (const Member& member : members) {
    if (out.size() > 1) out += ",";
    append_json_string(out, member.name);
    out += ":" + member.value;
  }
  return out + "}";
}

std::string json_string(std::string_view s) {
  std::string out;
  append_json_string(out, s.substr(0, kMaxWhy));
  return out;
}

const char* boolean(bool b) { return b ? "true" : "false"; }

// The path that execv takes for `command`, searched in PATH when it has no '/'.
std::string resolve(const std::string& command) {
  if (command.find('/') != std::string::npos) return command;
  const char* env = std::getenv("PATH");
  std::string dirs = env ? env : "/usr/bin:/bin";
  for (size_t start = 0; start <= dirs.size();) {
    size_t end = dirs.find(':', start);
    if (end == std::string::npos) end = dirs.size();
    std::string dir = dirs.substr(start, end - start);
    std::string candidate = (dir.empty() ? "." : dir) + "/" + command;
    if (::access(candidate.c_str(), X_OK) == 0) return candidate;
    start = end + 1;
  }
  return command;
}

// This process's children: the processes it started, and, as the subreaper,
// those whose parents exited before them.
std::vector<pid_t> children() {
  std::vector<pid_t> out;
  bool listed = false;
  if (DIR* tasks = ::opendir("/proc/self/task")) {
    while (dirent* task = ::readdir(tasks)) {
      if (task->d_name[0] == '.') continue;
      std::ifstream file(std::string("/proc/self/task/") + task->d_name + "/children");
      if (!file) continue;
      listed = true;
      pid_t pid;
      while (file >> pid) out.push_back(pid);
    }
    ::closedir(tasks);
  }
  if (listed) return out;
  // Without CONFIG_PROC_CHILDREN: every process's parent, from /proc/<pid>/stat.
  pid_t self = ::getpid();
  if (DIR* proc = ::opendir("/proc")) {
    while (dirent* entry = ::readdir(proc)) {
      char* end;
      long pid = std::strtol(entry->d_name, &end, 10);
      if (*end != '\0' || pid <= 0) continue;
      std::ifstream file(std::string("/proc/") + entry->d_name + "/stat");
      std::string stat((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
      size_t paren = stat.rfind(')');
      if (paren == std::string::npos) continue;
      char state;
      long ppid;
      if (std::sscanf(stat.c_str() + paren + 1, " %c %ld", &state, &ppid) == 2 && ppid == self)
        out.push_back(static_cast<pid_t>(pid));
    }
    ::closedir(proc);
  }
  return out;
}

class Agent {
 public:
  explicit Agent(const AgentOptions& options)
      : options_(options),
        supervisor_(options.identity, options.deadlines, monotonic_ms()),
        status_(options.status_fd) {}

  int run();

 private:
  bool setup();
  bool spawn();
  void dispatch(const epoll_event& event);
  void read_trainer();
  void drop_trainer();
  void read_status();
  void read_signals();
  void reap();
  void fault(const char* source, const std::string& why);
  void stop();
  void kill_all();
  void driver_gone();
  bool group_empty();
  bool no_children() const;
  bool done() { return exited_ && group_empty() && no_children(); }
  void send(const char* kind, const std::string& payload);
  void enqueue(const std::string& frame);
  void flush();
  size_t pending() const { return out_.size() - out_pos_; }
  void watch(int fd, uint32_t events);
  void unwatch(int fd);
  void watch_status();
  void arm(int64_t now);
  void finish();
  int exit_status() const;
  void log(const std::string& what) const {
    std::fprintf(stderr, "selene_rt_agent[%lld]: %s\n",
                 static_cast<long long>(options_.identity.rank), what.c_str());
  }

  const AgentOptions& options_;
  Supervisor supervisor_;
  FrameDecoder decoder_;
  Fd epoll_, signals_, timer_, pidfd_, trainer_;
  int status_;  // the driver's, not owned
  pid_t pid_ = -1;  // the trainer, which leads its process group
  bool spawned_ = false;
  bool exited_ = false;
  int wait_status_ = 0;
  bool group_gone_ = false;
  bool signalled_ = false;
  bool driver_gone_ = false;
  bool reading_ = true;
  uint32_t status_events_ = 0;
  std::optional<int64_t> killed_ms_;
  int64_t seq_ = 0;
  std::string out_;
  size_t out_pos_ = 0;
};

bool Agent::setup() {
  struct sigaction ignore = {};
  ignore.sa_handler = SIG_IGN;
  ::sigaction(SIGPIPE, &ignore, nullptr);
  sigset_t mask;
  sigemptyset(&mask);
  for (int sig : {SIGTERM, SIGINT, SIGHUP, SIGCHLD}) sigaddset(&mask, sig);
  if (::sigprocmask(SIG_BLOCK, &mask, nullptr) != 0) return false;
  signals_.reset(::signalfd(-1, &mask, SFD_CLOEXEC | SFD_NONBLOCK));
  epoll_.reset(::epoll_create1(EPOLL_CLOEXEC));
  timer_.reset(::timerfd_create(CLOCK_MONOTONIC, TFD_CLOEXEC | TFD_NONBLOCK));
  if (!signals_ || !epoll_ || !timer_) return false;
  if (::prctl(PR_SET_CHILD_SUBREAPER, 1) != 0) return false;
  int flags = ::fcntl(status_, F_GETFL);
  if (flags < 0 || ::fcntl(status_, F_SETFL, flags | O_NONBLOCK) != 0 ||
      ::fcntl(status_, F_SETFD, FD_CLOEXEC) != 0)
    return false;
  watch(signals_.get(), EPOLLIN);
  watch(timer_.get(), EPOLLIN);
  watch_status();
  return true;
}

bool Agent::spawn() {
  int pair[2];
  if (::socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, pair) != 0) {
    fault("spawn", "socketpair: " + errno_text(errno));
    return false;
  }
  trainer_.reset(pair[0]);
  Fd theirs(pair[1]);
  if (::fcntl(trainer_.get(), F_SETFL, O_NONBLOCK) != 0) {
    fault("spawn", "fcntl: " + errno_text(errno));
    return false;
  }
  int report[2];
  if (::pipe2(report, O_CLOEXEC) != 0) {
    fault("spawn", "pipe2: " + errno_text(errno));
    return false;
  }
  Fd report_read(report[0]), report_write(report[1]);
  std::vector<std::string> args = options_.trainer;
  args.push_back("--events=fd:" + std::to_string(theirs.get()));
  std::string path = resolve(args[0]);
  std::vector<char*> argv;
  for (std::string& arg : args) argv.push_back(arg.data());
  argv.push_back(nullptr);
  sigset_t none;
  sigemptyset(&none);
  struct sigaction fallback = {};
  fallback.sa_handler = SIG_DFL;
  pid_t agent = ::getpid();
  pid_t pid = ::fork();
  if (pid < 0) {
    fault("spawn", "fork: " + errno_text(errno));
    return false;
  }
  if (pid == 0) {
    // Async-signal-safe calls only, up to execv.
    ::setpgid(0, 0);
    ::prctl(PR_SET_PDEATHSIG, SIGKILL);
    if (::getppid() != agent) ::_exit(127);
    ::sigaction(SIGPIPE, &fallback, nullptr);
    ::sigprocmask(SIG_SETMASK, &none, nullptr);
    ::fcntl(theirs.get(), F_SETFD, 0);
    ::execv(path.c_str(), argv.data());
    int error = errno;
    ssize_t written = ::write(report_write.get(), &error, sizeof error);
    (void)written;
    ::_exit(127);
  }
  ::setpgid(pid, pid);
  pid_ = pid;
  theirs.reset();
  report_write.reset();
  int error = 0;
  ssize_t n;
  do {
    n = ::read(report_read.get(), &error, sizeof error);
  } while (n < 0 && errno == EINTR);
  if (n == sizeof error) {
    int status;
    ::waitpid(pid, &status, 0);
    pid_ = -1;
    group_gone_ = true;
    fault("spawn", "the trainer did not start: " + path + ": " + errno_text(error));
    return false;
  }
  spawned_ = true;
  pidfd_.reset(static_cast<int>(::syscall(SYS_pidfd_open, pid, 0)));
  if (pidfd_) watch(pidfd_.get(), EPOLLIN);
  watch(trainer_.get(), EPOLLIN | EPOLLRDHUP);
  return true;
}

void Agent::watch(int fd, uint32_t events) {
  epoll_event event = {};
  event.events = events;
  event.data.fd = fd;
  if (::epoll_ctl(epoll_.get(), EPOLL_CTL_MOD, fd, &event) != 0 && errno == ENOENT)
    ::epoll_ctl(epoll_.get(), EPOLL_CTL_ADD, fd, &event);
}

void Agent::unwatch(int fd) { ::epoll_ctl(epoll_.get(), EPOLL_CTL_DEL, fd, nullptr); }

void Agent::watch_status() {
  uint32_t events = EPOLLIN | EPOLLRDHUP;
  if (pending()) events |= EPOLLOUT;
  if (events == status_events_) return;
  watch(status_, events);
  status_events_ = events;
}

void Agent::dispatch(const epoll_event& event) {
  int fd = event.data.fd;
  if (trainer_ && fd == trainer_.get()) {
    read_trainer();
  } else if (fd == status_ && !driver_gone_) {
    if (event.events & EPOLLOUT) flush();
    if (event.events & (EPOLLIN | EPOLLRDHUP | EPOLLHUP | EPOLLERR)) read_status();
  } else if (fd == signals_.get()) {
    read_signals();
  } else if (pidfd_ && fd == pidfd_.get()) {
    reap();
  } else if (fd == timer_.get()) {
    uint64_t expirations;
    ssize_t n = ::read(timer_.get(), &expirations, sizeof expirations);
    (void)n;
  }
}

void Agent::read_trainer() {
  char buffer[kReadBytes];
  while (trainer_ && reading_) {
    ssize_t n = ::read(trainer_.get(), buffer, sizeof buffer);
    if (n < 0 && errno == EINTR) continue;
    if (n < 0 && errno == EAGAIN) return;
    if (n <= 0) {
      drop_trainer();
      return;
    }
    std::vector<std::string> bodies;
    std::string error;
    if (!decoder_.feed(std::string_view(buffer, static_cast<size_t>(n)), bodies, &error)) {
      fault("protocol", "the trainer broke the wire format: " + error);
      drop_trainer();
      return;
    }
    for (const std::string& body : bodies) {
      std::optional<Record> record = parse_record(body, &error);
      if (!record) {
        fault("protocol", "the trainer broke the wire format: " + error);
        drop_trainer();
        return;
      }
      bool forward;
      if (std::optional<std::string> why = supervisor_.accept(*record, monotonic_ms(), &forward)) {
        fault("protocol", *why);
        drop_trainer();
        return;
      }
      if (forward) enqueue(encode_frame(body));
    }
    if (pending() >= kMaxQueueBytes) {
      reading_ = false;
      unwatch(trainer_.get());
    }
  }
}

void Agent::drop_trainer() {
  if (!trainer_) return;
  unwatch(trainer_.get());
  trainer_.reset();
}

void Agent::read_status() {
  char buffer[256];
  while (true) {
    ssize_t n = ::read(status_, buffer, sizeof buffer);
    if (n > 0) continue;
    if (n < 0 && errno == EINTR) continue;
    if (n < 0 && errno == EAGAIN) return;
    driver_gone();
    return;
  }
}

void Agent::read_signals() {
  signalfd_siginfo info;
  while (::read(signals_.get(), &info, sizeof info) == sizeof info) {
    if (info.ssi_signo == SIGCHLD) {
      reap();
    } else if (!supervisor_.stopping()) {
      log("stopping the trainer on signal " + std::to_string(info.ssi_signo));
      stop();
    }
  }
}

void Agent::reap() {
  while (true) {
    int status;
    pid_t pid = ::waitpid(-1, &status, WNOHANG);
    if (pid <= 0) return;
    if (pid == pid_) {
      exited_ = true;
      wait_status_ = status;
      supervisor_.exited();
      if (pidfd_) {
        unwatch(pidfd_.get());
        pidfd_.reset();
      }
    }
  }
}

void Agent::fault(const char* source, const std::string& why) {
  log(std::string(source) + ": " + why);
  send("fault", object({{"source", json_string(source)}, {"why", json_string(why)}}));
  stop();
}

void Agent::stop() {
  if (!supervisor_.stop(monotonic_ms())) return;
  if (pid_ > 0 && !group_gone_ && ::kill(-pid_, SIGTERM) == 0) signalled_ = true;
}

void Agent::kill_all() {
  if (!killed_ms_) killed_ms_ = monotonic_ms();
  if (pid_ > 0 && !group_empty() && ::kill(-pid_, SIGKILL) == 0) signalled_ = true;
  for (pid_t child : children()) {
    if (::kill(child, SIGKILL) == 0) signalled_ = true;
  }
}

void Agent::driver_gone() {
  if (driver_gone_) return;
  driver_gone_ = true;
  out_.clear();
  out_pos_ = 0;
  unwatch(status_);
  log("the driver's stream closed; stopping the trainer");
  stop();
}

bool Agent::group_empty() {
  if (group_gone_ || pid_ <= 0) return true;
  if (::kill(-pid_, 0) != 0 && errno == ESRCH) group_gone_ = true;
  return group_gone_;
}

bool Agent::no_children() const {
  siginfo_t info = {};
  return ::waitid(P_ALL, 0, &info, WEXITED | WNOHANG | WNOWAIT) != 0 && errno == ECHILD;
}

void Agent::send(const char* kind, const std::string& payload) {
  enqueue(encode_frame(agent_record(options_.identity, seq_++, supervisor_.checked(), kind,
                                    payload, clock_ns(CLOCK_MONOTONIC),
                                    clock_ns(CLOCK_REALTIME))));
}

void Agent::enqueue(const std::string& frame) {
  if (driver_gone_) return;
  out_ += frame;
  flush();
}

void Agent::flush() {
  while (!driver_gone_ && out_pos_ < out_.size()) {
    ssize_t n = ::write(status_, out_.data() + out_pos_, out_.size() - out_pos_);
    if (n > 0) {
      out_pos_ += static_cast<size_t>(n);
    } else if (n < 0 && errno == EINTR) {
      continue;
    } else if (n < 0 && errno == EAGAIN) {
      break;
    } else {
      driver_gone();
      return;
    }
  }
  if (out_pos_ == out_.size()) {
    out_.clear();
    out_pos_ = 0;
  } else if (out_pos_ >= kMaxQueueBytes) {
    out_.erase(0, out_pos_);
    out_pos_ = 0;
  }
  if (driver_gone_) return;
  watch_status();
  if (!reading_ && trainer_ && pending() < kMaxQueueBytes / 2) {
    reading_ = true;
    watch(trainer_.get(), EPOLLIN | EPOLLRDHUP);
  }
}

void Agent::arm(int64_t now) {
  std::optional<int64_t> at;
  if (exited_ || supervisor_.kill_due(now)) {
    at = now + kPollMs;
  } else {
    at = supervisor_.next_wakeup();
  }
  itimerspec spec = {};
  if (at) {
    int64_t ns = std::max<int64_t>(*at, 1) * 1000000;
    spec.it_value.tv_sec = ns / 1000000000;
    spec.it_value.tv_nsec = ns % 1000000000;
  }
  ::timerfd_settime(timer_.get(), TFD_TIMER_ABSTIME, &spec, nullptr);
}

int Agent::exit_status() const {
  if (!spawned_) return 127;
  if (!exited_) return 128 + SIGKILL;
  if (WIFEXITED(wait_status_)) return WEXITSTATUS(wait_status_);
  if (WIFSIGNALED(wait_status_)) return 128 + WTERMSIG(wait_status_);
  return 125;
}

void Agent::finish() {
  // The records the trainer sent before it exited.
  if (trainer_) {
    reading_ = true;
    read_trainer();
  }
  bool empty = !spawned_ || done();
  std::string code = "null", sig = "null";
  if (exited_ && WIFEXITED(wait_status_)) code = std::to_string(WEXITSTATUS(wait_status_));
  if (exited_ && WIFSIGNALED(wait_status_)) sig = std::to_string(WTERMSIG(wait_status_));
  send("exited", object({{"code", code},
                         {"signal", sig},
                         {"started", boolean(spawned_)},
                         {"terminated", boolean(signalled_)},
                         {"empty", boolean(empty)},
                         {"repeated", std::to_string(supervisor_.repeated())}}));
  if (!empty) log("a process the trainer started is left");
  int64_t until = monotonic_ms() + kFlushMs;
  while (!driver_gone_ && pending() > 0) {
    int64_t left = until - monotonic_ms();
    if (left <= 0) break;
    pollfd p = {status_, POLLOUT, 0};
    ::poll(&p, 1, static_cast<int>(left));
    flush();
  }
}

int Agent::run() {
  if (!setup()) {
    log("cannot set up: " + errno_text(errno));
    return 127;
  }
  if (!spawn()) {
    finish();
    return exit_status();
  }
  send("supervising", object({{"agent_pid", std::to_string(::getpid())},
                              {"trainer_pid", std::to_string(pid_)},
                              {"trainer_pgid", std::to_string(pid_)}}));
  while (true) {
    int64_t now = monotonic_ms();
    if (std::optional<std::string> why = supervisor_.overdue(now)) fault("deadline", *why);
    // Once the trainer exited, what it left goes too.
    if (exited_ && !supervisor_.stopping() && !(group_empty() && no_children())) stop();
    if (supervisor_.kill_due(now)) kill_all();
    if (done()) break;
    if (killed_ms_ && now - *killed_ms_ > kKillMs) break;
    arm(now);
    epoll_event events[8];
    int n = ::epoll_wait(epoll_.get(), events, 8, -1);
    if (n < 0) {
      if (errno == EINTR) continue;
      log("epoll_wait: " + errno_text(errno));
      stop();
      kill_all();
      break;
    }
    for (int i = 0; i < n; i++) dispatch(events[i]);
  }
  finish();
  return exit_status();
}

}  // namespace

int run_agent(const AgentOptions& options) { return Agent(options).run(); }

}  // namespace selene_rt
