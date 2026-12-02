// See checked_imports.md for the request selection and parity contract.
// Each checked session owns one import graph. Replay every observed file query
// before reusing it, including unsuccessful lookups. A changed file, alias,
// search path or define starts a new graph. Only the generated entry and its
// authored source share a private module name inside that graph.
using Slang::ComPtr;
namespace {
namespace checked_import_rules {
constexpr char rootFilename[] = "program.slang";
constexpr char entryName[] = "vork_entry";
const std::string logicalRoot = "/__vork_unit";
const std::string privatePrefix = "__vork_checked_";
// Wire spellings sent by Rust's CheckedImport. Other nonempty names are
// native material module names.
constexpr char identityMode[] = "@identity";
constexpr char effectsMode[] = "@effects";
constexpr char wrapperMode[] = "@wrapper";
constexpr char engineMode[] = "@engine";
constexpr unsigned rootLimit = 32;
constexpr char outputFlag[] = "-o";
constexpr char depfileFlag[] = "-depfile";
constexpr char includeFlag[] = "-I";
constexpr const char *identityOnlyFlags[] = {"-no-codegen", "-dump-ast"};
constexpr const char *requestOnlyFlags[] = {"-entry", "-stage", "-notes-disable"};

template <size_t N>
bool contains(const char *const (&flags)[N], const std::string &arg) {
  for (auto flag : flags)
    if (arg == flag)
      return true;
  return false;
}
} // namespace checked_import_rules

using namespace checked_import_rules;
struct Resolver {
  void *context{};
  Read remote{};
  std::string root, answer;
  bool privatePathReferenced = false;
  using Key = std::pair<int, std::string>;
  using Value = std::optional<std::string>;
  std::map<Key, Value> reads;

  // The filesystem callback joins paths using the host separator. Slang's
  // checked graph must use the same virtual spelling for every request.
  static std::string path(std::string s) {
#ifdef _WIN32
    for (auto &c : s)
      if (c == '\\')
        c = '/';
#endif
    return s;
  }
  static std::string rebase(const std::string &s, const std::string &from,
                            const std::string &to) {
    if (s == from)
      return to;
    if (s.compare(0, from.size() + 1, from + "/") == 0)
      return to + s.substr(from.size());
    return s;
  }
  Value ask(int op, const std::string &path, const char *extra = nullptr) {
    auto physical = rebase(Resolver::path(path), logicalRoot, root);
    auto tail = rebase(Resolver::path(extra ? extra : ""), logicalRoot, root);
    const unsigned char *data = nullptr;
    size_t size = 0;
    if (remote(context, op, physical.c_str(), tail.c_str(), &data, &size) < 0)
      return {};
    std::string value;
    if (size)
      value.assign(reinterpret_cast<const char *>(data), size);
    if (op == 1 || op >= 3)
      value = rebase(Resolver::path(std::move(value)), root, logicalRoot);
    return value;
  }
  static int read(void *ptr, int op, const char *p, const char *extra,
                  const unsigned char **data, size_t *size) {
    auto &self = *static_cast<Resolver *>(ptr);
    // Paths in an import literal may be absolute. The virtual root is
    // private to this cache and must never change an authored lookup.
    if (extra && path(extra).find(logicalRoot) == 0)
      self.privatePathReferenced = true;
    auto value = self.ask(op, p, extra);
    if (op <= 2)
      self.reads[{op, path(p)}] = value;
    if (!value)
      return -1;
    self.answer = std::move(*value);
    *data = reinterpret_cast<const unsigned char *>(self.answer.data());
    *size = self.answer.size();
    return 0;
  }
  bool current() {
    for (auto &[key, old] : reads)
      if (ask(key.first, key.second) != old)
        return false;
    return true;
  }
};
struct CheckedImports {
  Resolver resolver;
  Files files{&resolver, Resolver::read};
  ComPtr<slang::ISession> session;
  std::vector<std::string> options;
  unsigned count = 0;
  bool compile(slang::IGlobalSession *global, const char *directory, int argc,
               const char *const *argv, bool identity,
               void *context, Read read, Emit emit) {
    auto main = std::filesystem::u8path(argv[0]);
    if (main.filename() != rootFilename)
      return false;
    resolver.root = main.parent_path().generic_u8string();
    resolver.context = context;
    resolver.remote = read;
    std::string depfile, output, target;
    std::vector<std::string> args = {includeFlag, Resolver::path(directory)};
    for (int i = 1; i < argc; ++i) {
      std::string a = argv[i];
      if (i + 1 < argc && a == "-target")
        target = argv[i + 1];
      if (i + 1 < argc && a == outputFlag)
        output = argv[++i];
      else if (i + 1 < argc && a == depfileFlag)
        depfile = argv[++i];
      // Only the ordinary request dumps ASTs for source diagnostics.
      else if (identity && contains(identityOnlyFlags, a))
        continue;
      else if (i + 1 < argc &&
               contains(requestOnlyFlags, a))
        ++i;
      else if (i + 1 < argc && a == includeFlag) {
        args.push_back(a);
        args.push_back(Resolver::rebase(Resolver::path(argv[++i]), resolver.root, logicalRoot));
      } else
        args.push_back(a);
    }
    if ((!identity && output.empty()) || depfile.empty())
      return false;
    // Slang retains every loaded module until its session is destroyed.
    // Bound that working set on scenes with arbitrarily many materials.
    if (!session || args != options || count >= rootLimit || !resolver.current()) {
      resolver.privatePathReferenced = false;
      count = 0;
      session.setNull();
      resolver.reads.clear();
      std::vector<const char *> pointers;
      for (auto &arg : args)
        pointers.push_back(arg.c_str());
      slang::SessionDesc desc;
      ComPtr<ISlangUnknown> allocation;
      if (SLANG_FAILED(global->parseCommandLineArguments(
              pointers.size(), pointers.data(), &desc, allocation.writeRef())))
        return false;
      desc.fileSystem = &files;
      if (SLANG_FAILED(global->createSession(desc, session.writeRef())))
        return false;
      options = std::move(args);
    }
    auto mainPath = logicalRoot + "/" + main.filename().generic_u8string();
    if (identity) {
      // The token pass replays Slang's file type and canonical-name probes.
      resolver.ask(2, mainPath);
      resolver.ask(1, mainPath);
    }
    auto src = resolver.ask(0, mainPath);
    if (!src || src->find('\0') != std::string::npos ||
        src->find(privatePrefix) != std::string::npos ||
        src->find(logicalRoot) != std::string::npos)
      return false;
    auto suffix = std::to_string(++count);
    auto rootId = privatePrefix + "root_" + suffix;
    auto rootFile = logicalRoot + "/" + rootId + ".slang";
    ComPtr<slang::IBlob> diag;
    auto m = session->loadModuleFromSourceString(
        rootId.c_str(), rootFile.c_str(), src->c_str(), diag.writeRef());
    if (!m || (diag && diag->getBufferSize()))
      return false;
    std::vector<std::string> dependencies;
    // External imports use the ordinary compiler request. Never let a
    // private module from a preceding request satisfy a current import.
    for (int i = 0; i < m->getDependencyFileCount(); ++i) {
      auto p = Resolver::path(m->getDependencyFilePath(i));
      if (p == rootFile)
        p = mainPath;
      else if (p.find(privatePrefix) != std::string::npos ||
               p.compare(0, logicalRoot.size() + 1, logicalRoot + "/") != 0)
        return false;
      dependencies.push_back(Resolver::rebase(p, logicalRoot, resolver.root));
    }
    if (identity) {
      if (resolver.privatePathReferenced) return false;
      for (auto &p : dependencies)
        emit(context, 3, depfile.c_str(), p.data(), p.size());
      return true;
    }
    ComPtr<slang::IEntryPoint> entry;
    if (SLANG_FAILED(
            m->findEntryPointByName(entryName, entry.writeRef())))
      return false;
    slang::IComponentType *parts[] = {m, entry.get()};
    ComPtr<slang::IComponentType> composite, linked;
    ComPtr<slang::IBlob> code;
    auto succeeded = [&](SlangResult result) {
      return SLANG_SUCCEEDED(result) && (!diag || !diag->getBufferSize());
    };
    if (!succeeded(session->createCompositeComponentType(
            parts, 2, composite.writeRef(), diag.writeRef())) ||
        !succeeded(composite->link(linked.writeRef(), diag.writeRef())) ||
        !succeeded(
            linked->getEntryPointCode(0, 0, code.writeRef(), diag.writeRef())))
      return false;
    if (resolver.privatePathReferenced)
      return false;
    // Match slangc's native newlines for text targets, preserving SPIR-V bytes.
    const bool text = target == "wgsl" || target == "metal";
    std::ofstream out(std::filesystem::u8path(output),
                      text ? std::ios::out : std::ios::binary);
    out.write(static_cast<const char *>(code->getBufferPointer()),
              code->getBufferSize());
    out.close();
    if (!out)
      return false;
    for (auto &p : dependencies)
      emit(context, 3, depfile.c_str(), p.data(), p.size());
    return true;
  }
};
} // namespace
