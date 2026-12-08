"""Runs scoreboard answers under an audit hook that denies by default. A guard, not a sandbox.

Started by scoreboard.py as `python -I -B -S scoreboard_child.py CASES` in the task folder, with no console. Prints one
JSON line. A denied action ends the process with exit code 97, so catching the error does not help.

Nothing that can run other code inside the hook may be reachable: no garbage collector, no signals, no native memory
types (ctypes is never loaded). The hook is one function that calls only built-in functions. That last part holds on
Windows only: elsewhere paths are resolved by os.path.realpath, which is Python code that scored code can change.
"""
import importlib
import json
import os
import sys


def library_only():
    """Drop the interpreter's own folder; keep the standard library."""
    own = {os.path.normcase(part) for part in (os.path.dirname(sys.executable), sys.prefix, sys.base_prefix, sys.exec_prefix, sys.base_exec_prefix)}
    sys.path[:] = [part for part in sys.path if os.path.normcase(part) not in own]


def guard(folder, genome, library):
    """Install the hook. Everything it uses is local to it, so changing a module or a builtin later does not reach it."""
    import _imp
    import _thread
    import gc
    refused = frozenset(('ctypes', '_ctypes', '_posixsubprocess', '_xxsubinterpreters', '_interpreters', 'gc', '_signal', 'signal'))
    free = frozenset(('compile', 'exec', 'builtins.id', 'object.__getattr__', 'object.__setattr__', 'object.__delattr__',
                      'function.__new__',          # an existing code object only, as __code__ and exec already allow; new bytecode stays denied
                      'sys._getframe', 'sys._getframemodulename'))
    # Only these compiled standard-library modules load. Others open files, sockets, databases or native code without an event.
    extensions = frozenset(('_bisect', '_blake2', '_bz2', '_contextvars', '_csv', '_datetime', '_decimal', '_hashlib', '_heapq', '_json',
                            '_lzma', '_md5', '_opcode', '_queue', '_random', '_sha1', '_sha2', '_sha3', '_statistics', '_struct',
                            '_typing', '_uuid', '_zoneinfo', 'array', 'binascii', 'cmath', 'math', 'unicodedata', 'zlib'))
    for name in sys.builtin_module_names:          # the permitted ones now: they cannot be created later
        if name not in refused:
            importlib.import_module(name)
    for name in ('io', 'posixpath', 'importlib.machinery', 'importlib.util'):          # from Python 3.14, loading these frozen modules is an unmarshal event
        importlib.import_module(name)
    gc.collect()
    gc.disable()
    for name in ('gc', '_signal', 'signal'):
        sys.modules.pop(name, None)
    del _imp.create_builtin                        # makes a module with no import event
    del _thread.interrupt_main                     # raises at the hook's first instruction and hands out its frame
    leave, kind, text, raw, number, everything, os_error, denied = os._exit, type, str, bytes, int, BaseException, OSError, 97
    windows, sep = os.name == 'nt', os.sep
    read_only = os.O_RDONLY | getattr(os, 'O_BINARY', 0) | getattr(os, 'O_NOINHERIT', 0) | getattr(os, 'O_CLOEXEC', 0)
    if windows:
        import nt
        final, whole = nt._getfinalpathname, nt._getfullpathname
    else:
        final, whole = os.path.realpath, None
    roots = [final(part).lower() if windows else final(part) for part in (folder, genome, *(p for p in library if os.path.exists(p)))]
    folder, genome, library = roots[0], roots[1], tuple(roots[2:])
    in_folder, in_genome = folder + sep, genome + sep
    packages = (sep + 'site-packages', sep + 'dist-packages')

    def hook(event, args):
        try:
            path, reading, own, good = None, True, True, False
            if event in free:
                good = True
            elif event == 'import':
                name, path = args[0], args[1]
                if kind(name) is not text:
                    path = None
                elif path is None:
                    good = name not in refused
                elif name.rpartition('.')[2] in extensions:
                    own = False                    # compiled code only from the standard library, never the task folder
                else:
                    path = None
            elif event == 'open':
                path, reading = (args[0], not args[2] & ~read_only) if kind(args[2]) is number else (None, False)
            elif event == 'os.listdir' or event == 'os.scandir':
                path = '.' if args[0] is None else args[0]
            if kind(path) is raw:
                path = path.decode('utf-8', 'surrogateescape')
            if kind(path) is text:
                if windows:
                    try:
                        path = final(path).lower()
                    except os_error:               # not there yet: its folder must be
                        parent, _, name = whole(path).rpartition('\\')
                        path = final(parent + '\\').lower().rstrip('\\') + '\\' + name.lower()
                        if ':' in name:
                            leave(denied)
                else:
                    path = final(path)
                if path != genome and not path.startswith(in_genome):
                    if own and (path == folder or path.startswith(in_folder)):
                        good = True
                    elif reading and packages[0] not in path and packages[1] not in path:
                        for base in library:
                            if path == base or path.startswith(base + sep):
                                good = True
            if good:
                return
        except everything:
            pass
        leave(denied)

    sys.addaudithook(hook)


def answer(case, folder):
    try:
        if 'json' in case:
            with open(os.path.join(folder, case['json']), encoding='utf-8') as stream:
                value = json.load(stream)
        else:
            module, _, name = case['call'].partition(':')
            value = importlib.import_module(module)
            for part in name.split('.'):
                value = getattr(value, part)
            value = value(*case['args'])
        return {'value': json.loads(json.dumps(value, allow_nan=False))}
    except BaseException as error:
        return {'error': type(error).__name__}


def main():
    library_only()
    sys.implementation.cache_tag = None        # compile sources; unmarshalling bytecode stays denied
    leave, write, flush, dump = os._exit, sys.stdout.write, sys.stdout.flush, json.dumps
    folder, cases = os.getcwd(), json.loads(sys.argv[1])
    globals().pop('guard')(folder, os.path.dirname(os.path.abspath(__file__)), tuple(sys.path))
    sys.path.append(folder)
    line = dump({'results': [answer(case, folder) for case in cases]})
    write(line + '\n')
    flush()
    leave(0)          # ordinary shutdown raises audit events


main()
