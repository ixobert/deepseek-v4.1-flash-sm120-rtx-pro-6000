import type { IFileSystem } from "just-bash";

export interface TestCaseResult {
  name: string;
  passed: boolean;
  durationMs: number;
  error?: string;
}

export interface TestRunResult {
  passed: number;
  failed: number;
  total: number;
  durationMs: number;
  stdout: string;
  stderr: string;
  exitCode: number;
  cases: TestCaseResult[];
}

function deepEqual(a: unknown, b: unknown): boolean {
  if (Object.is(a, b)) return true;
  if (typeof a !== typeof b || a === null || b === null) return false;
  if (a instanceof Date && b instanceof Date) return a.getTime() === b.getTime();
  if (a instanceof RegExp && b instanceof RegExp) return a.source === b.source && a.flags === b.flags;
  if (Array.isArray(a) || Array.isArray(b)) {
    if (!Array.isArray(a) || !Array.isArray(b) || a.length !== b.length) return false;
    for (let i = 0; i < a.length; i++) {
      if (!deepEqual(a[i], b[i])) return false;
    }
    return true;
  }
  if (a instanceof Set && b instanceof Set) {
    if (a.size !== b.size) return false;
    for (const v of a) {
      if (!b.has(v)) return false;
    }
    return true;
  }
  if (a instanceof Map && b instanceof Map) {
    if (a.size !== b.size) return false;
    for (const [k, v] of a) {
      if (!b.has(k) || !deepEqual(v, b.get(k))) return false;
    }
    return true;
  }
  if (typeof a === "object" && typeof b === "object") {
    const aObj = a as Record<string, unknown>;
    const bObj = b as Record<string, unknown>;
    const aKeys = Object.keys(aObj).filter((k) => aObj[k] !== undefined);
    const bKeys = Object.keys(bObj).filter((k) => bObj[k] !== undefined);
    if (aKeys.length !== bKeys.length) return false;
    for (const k of aKeys) {
      if (!Object.prototype.hasOwnProperty.call(bObj, k)) return false;
      if (!deepEqual(aObj[k], bObj[k])) return false;
    }
    return true;
  }
  return false;
}

function matchObject(actual: unknown, expected: unknown): boolean {
  if (expected === null || typeof expected !== "object") {
    return deepEqual(actual, expected);
  }
  if (actual === null || typeof actual !== "object") return false;
  if (Array.isArray(expected)) {
    if (!Array.isArray(actual) || actual.length !== expected.length) return false;
    return expected.every((item, idx) => matchObject(actual[idx], item));
  }
  for (const [k, v] of Object.entries(expected as Record<string, unknown>)) {
    if (!(k in (actual as Record<string, unknown>))) return false;
    if (!matchObject((actual as Record<string, unknown>)[k], v)) return false;
  }
  return true;
}

function fmt(v: unknown): string {
  try {
    if (typeof v === "string") return JSON.stringify(v);
    if (v instanceof Error) return `${v.name}: ${v.message}`;
    return JSON.stringify(v);
  } catch {
    return String(v);
  }
}

function createMatchers(actual: unknown, inverted = false) {
  const assert = (cond: boolean, message: string) => {
    const ok = inverted ? !cond : cond;
    if (!ok) {
      throw new Error(inverted ? `Expected NOT: ${message}` : message);
    }
  };

  const matchers = {
    toBe(expected: unknown) {
      assert(Object.is(actual, expected), `Expected ${fmt(actual)} to be ${fmt(expected)}`);
    },
    toEqual(expected: unknown) {
      assert(deepEqual(actual, expected), `Expected ${fmt(actual)} to equal ${fmt(expected)}`);
    },
    toStrictEqual(expected: unknown) {
      assert(deepEqual(actual, expected), `Expected ${fmt(actual)} to strictly equal ${fmt(expected)}`);
    },
    toMatchObject(expected: Record<string, unknown>) {
      assert(matchObject(actual, expected), `Expected ${fmt(actual)} to match object ${fmt(expected)}`);
    },
    toBeTruthy() {
      assert(Boolean(actual), `Expected ${fmt(actual)} to be truthy`);
    },
    toBeFalsy() {
      assert(!actual, `Expected ${fmt(actual)} to be falsy`);
    },
    toBeNull() {
      assert(actual === null, `Expected ${fmt(actual)} to be null`);
    },
    toBeUndefined() {
      assert(actual === undefined, `Expected ${fmt(actual)} to be undefined`);
    },
    toBeDefined() {
      assert(actual !== undefined, `Expected value to be defined`);
    },
    toBeGreaterThan(expected: number) {
      assert(typeof actual === "number" && actual > expected, `Expected ${fmt(actual)} > ${expected}`);
    },
    toBeGreaterThanOrEqual(expected: number) {
      assert(typeof actual === "number" && actual >= expected, `Expected ${fmt(actual)} >= ${expected}`);
    },
    toBeLessThan(expected: number) {
      assert(typeof actual === "number" && actual < expected, `Expected ${fmt(actual)} < ${expected}`);
    },
    toBeLessThanOrEqual(expected: number) {
      assert(typeof actual === "number" && actual <= expected, `Expected ${fmt(actual)} <= ${expected}`);
    },
    toBeCloseTo(expected: number, precision = 2) {
      const eps = Math.pow(10, -precision) / 2;
      assert(
        typeof actual === "number" && Math.abs(actual - expected) < eps,
        `Expected ${fmt(actual)} to be close to ${expected} (precision ${precision})`,
      );
    },
    toHaveLength(expected: number) {
      const len = (actual as { length?: number } | null | undefined)?.length;
      assert(len === expected, `Expected length ${expected}, got ${fmt(len)}`);
    },
    toContain(expected: unknown) {
      const ok =
        typeof actual === "string"
          ? actual.includes(String(expected))
          : Array.isArray(actual)
            ? actual.some((item) => deepEqual(item, expected))
            : actual instanceof Set
              ? actual.has(expected)
              : false;
      assert(ok, `Expected ${fmt(actual)} to contain ${fmt(expected)}`);
    },
    toMatch(pattern: RegExp | string) {
      const str = String(actual);
      const ok = typeof pattern === "string" ? str.includes(pattern) : pattern.test(str);
      assert(ok, `Expected ${fmt(str)} to match ${String(pattern)}`);
    },
    toHaveProperty(key: string, value?: unknown) {
      const has = actual !== null && typeof actual === "object" && key in (actual as object);
      if (arguments.length >= 2) {
        assert(
          has && deepEqual((actual as Record<string, unknown>)[key], value),
          `Expected property ${key} to equal ${fmt(value)}`,
        );
      } else {
        assert(has, `Expected object to have property ${key}`);
      }
    },
    toThrow(expected?: string | RegExp | (new (...args: any[]) => Error)) {
      if (typeof actual !== "function") {
        throw new Error(`toThrow expects a function, got ${typeof actual}`);
      }
      let threw = false;
      let err: unknown;
      try {
        (actual as () => unknown)();
      } catch (e) {
        threw = true;
        err = e;
      }
      if (!threw) {
        assert(false, `Expected function to throw${expected ? ` matching ${String(expected)}` : ""}`);
        return;
      }
      if (expected === undefined) {
        assert(true, "Expected function not to throw");
        return;
      }
      const msg = err instanceof Error ? err.message : String(err);
      if (typeof expected === "string") {
        assert(msg.includes(expected), `Expected error message ${fmt(msg)} to include ${fmt(expected)}`);
      } else if (expected instanceof RegExp) {
        assert(expected.test(msg), `Expected error message ${fmt(msg)} to match ${String(expected)}`);
      } else if (typeof expected === "function") {
        assert(err instanceof expected, `Expected error to be instance of ${expected.name}`);
      }
    },
  };

  if (!inverted) {
    return {
      ...matchers,
      get not() {
        return createMatchers(actual, true);
      },
      rejects: {
        async toThrow(expected?: string | RegExp) {
          let threw = false;
          let err: unknown;
          try {
            await (actual as Promise<unknown>);
          } catch (e) {
            threw = true;
            err = e;
          }
          if (!threw) throw new Error("Expected promise to reject");
          if (expected !== undefined) {
            const msg = err instanceof Error ? err.message : String(err);
            const ok = typeof expected === "string" ? msg.includes(expected) : expected.test(msg);
            if (!ok) throw new Error(`Expected rejection ${fmt(msg)} to match ${String(expected)}`);
          }
        },
      },
      resolves: {
        async toEqual(expected: unknown) {
          const val = await (actual as Promise<unknown>);
          if (!deepEqual(val, expected)) {
            throw new Error(`Expected resolved ${fmt(val)} to equal ${fmt(expected)}`);
          }
        },
      },
    };
  }
  return matchers;
}

export async function snapshotVfsFiles(
  fs: IFileSystem,
  extraFiles?: Record<string, string>,
): Promise<Record<string, string>> {
  const files: Record<string, string> = {};
  for (const p of fs.getAllPaths()) {
    if (!p.startsWith("/workspace/")) continue;
    try {
      const st = await fs.stat(p);
      if (st.isFile) {
        files[p] = await fs.readFile(p);
      }
    } catch {
      // Skip non-file or unreadable entries
    }
  }
  if (extraFiles) {
    for (const [k, v] of Object.entries(extraFiles)) {
      files[k] = v;
    }
  }
  return files;
}

async function bundleVirtualEntry(
  entrypoint: string,
  files: Record<string, string>,
): Promise<{ ok: true; code: string } | { ok: false; error: string }> {
  let built: Awaited<ReturnType<typeof Bun.build>>;
  try {
    built = await Bun.build({
      entrypoints: [entrypoint],
      files,
      format: "iife",
      target: "browser",
      write: false,
      plugins: [
        {
          name: "vfs-sandbox",
          setup(build) {
            build.onResolve({ filter: /^bun:test$/ }, () => ({
              path: "bun:test",
              namespace: "vfs-test",
            }));
            build.onLoad({ filter: /.*/, namespace: "vfs-test" }, () => ({
              contents: "module.exports = __VFS_TEST_API__;",
              loader: "js",
            }));
            build.onResolve({ filter: /^[^./]/ }, (args) => {
              if (args.path === "bun:test") return undefined;
              throw new Error(`Disallowed external import in virtual workspace: "${args.path}"`);
            });
          },
        },
      ],
    });
  } catch (e) {
    const agg = e as { errors?: Array<{ text?: string; message?: string }> };
    if (Array.isArray(agg?.errors) && agg.errors.length > 0) {
      return { ok: false, error: agg.errors.map((x) => x.text ?? x.message ?? String(x)).join("\n") };
    }
    return { ok: false, error: e instanceof Error ? e.message : String(e) };
  }

  if (!built.success || !built.outputs[0]) {
    const msgs = built.logs.map((l) => `${l.level}: ${l.message}${l.position ? ` (${l.position.file}:${l.position.line}:${l.position.column})` : ""}`);
    return { ok: false, error: msgs.join("\n") || "Unknown bundle error" };
  }

  return { ok: true, code: await built.outputs[0].text() };
}

export async function runVfsTests(
  fs: IFileSystem,
  options: {
    entryFiles?: string[];
    filter?: string;
    extraFiles?: Record<string, string>;
  } = {},
): Promise<TestRunResult> {
  const t0 = performance.now();
  const files = await snapshotVfsFiles(fs, options.extraFiles);

  let testFiles = options.entryFiles;
  if (!testFiles || testFiles.length === 0) {
    testFiles = Object.keys(files)
      .filter((p) => p.startsWith("/workspace/") && /\.(test|spec)\.(ts|js)$/.test(p))
      .sort();
  }

  if (options.filter) {
    const f = options.filter.toLowerCase();
    const byFile = testFiles.filter((p) => p.toLowerCase().includes(f));
    if (byFile.length > 0) testFiles = byFile;
  }

  if (testFiles.length === 0) {
    return {
      passed: 0,
      failed: 0,
      total: 0,
      durationMs: performance.now() - t0,
      stdout: "",
      stderr: "No test files found matching *.test.ts or *.spec.ts\n",
      exitCode: 1,
      cases: [],
    };
  }

  const outLines: string[] = [];
  const errLines: string[] = [];
  const allCases: TestCaseResult[] = [];
  let totalPassed = 0;
  let totalFailed = 0;

  for (const file of testFiles) {
    const relFile = file.replace(/^\/workspace\//, "");
    const bundled = await bundleVirtualEntry(file, files);
    if (!bundled.ok) {
      totalFailed += 1;
      allCases.push({ name: `${relFile} (compile)`, passed: false, durationMs: 0, error: bundled.error });
      errLines.push(`FAIL ${relFile} (compile/bundle error):\n${bundled.error}`);
      continue;
    }

    interface RegisteredTest {
      name: string;
      fn: () => unknown | Promise<unknown>;
      beforeEachFns: Array<() => unknown | Promise<unknown>>;
      afterEachFns: Array<() => unknown | Promise<unknown>>;
    }

    const suiteStack: string[] = [];
    const beforeStack: Array<Array<() => unknown | Promise<unknown>>> = [[]];
    const afterStack: Array<Array<() => unknown | Promise<unknown>>> = [[]];
    const tests: RegisteredTest[] = [];

    const registerTest = (name: string, fn: () => unknown | Promise<unknown>) => {
      const fullName = [...suiteStack, name].join(" > ");
      tests.push({
        name: fullName,
        fn,
        beforeEachFns: beforeStack.flat(),
        afterEachFns: afterStack.flat(),
      });
    };

    const testApi = {
      describe(name: string, fn: () => void) {
        suiteStack.push(name);
        beforeStack.push([]);
        afterStack.push([]);
        try {
          fn();
        } finally {
          suiteStack.pop();
          beforeStack.pop();
          afterStack.pop();
        }
      },
      test: registerTest,
      it: registerTest,
      beforeEach(fn: () => unknown | Promise<unknown>) {
        beforeStack[beforeStack.length - 1]!.push(fn);
      },
      afterEach(fn: () => unknown | Promise<unknown>) {
        afterStack[afterStack.length - 1]!.push(fn);
      },
      expect(actual: unknown) {
        return createMatchers(actual, false);
      },
    };

    const capturedConsole = {
      log: (...args: unknown[]) => outLines.push(args.map((a) => (typeof a === "string" ? a : fmt(a))).join(" ")),
      warn: (...args: unknown[]) => errLines.push(args.map((a) => (typeof a === "string" ? a : fmt(a))).join(" ")),
      error: (...args: unknown[]) => errLines.push(args.map((a) => (typeof a === "string" ? a : fmt(a))).join(" ")),
    };

    try {
      const mod = { exports: {} };
      const runner = new Function("module", "exports", "__VFS_TEST_API__", "console", bundled.code);
      runner(mod, mod.exports, testApi, capturedConsole);
    } catch (e) {
      const msg = e instanceof Error ? e.stack || e.message : String(e);
      totalFailed += 1;
      allCases.push({ name: `${relFile} (load)`, passed: false, durationMs: 0, error: msg });
      errLines.push(`FAIL ${relFile} (runtime load error):\n${msg}`);
      continue;
    }

    outLines.push(`${relFile}:`);
    for (const t of tests) {
      if (options.filter && !file.toLowerCase().includes(options.filter.toLowerCase()) && !t.name.toLowerCase().includes(options.filter.toLowerCase())) {
        continue;
      }
      const tcStart = performance.now();
      try {
        for (const b of t.beforeEachFns) await b();
        await t.fn();
        for (const a of t.afterEachFns) await a();
        const dt = performance.now() - tcStart;
        totalPassed += 1;
        allCases.push({ name: t.name, passed: true, durationMs: dt });
        outLines.push(`  (pass) ${t.name} [${dt.toFixed(2)}ms]`);
      } catch (e) {
        const dt = performance.now() - tcStart;
        const msg = e instanceof Error ? e.message : String(e);
        totalFailed += 1;
        allCases.push({ name: t.name, passed: false, durationMs: dt, error: msg });
        outLines.push(`  (fail) ${t.name} [${dt.toFixed(2)}ms]`);
        errLines.push(`FAIL: ${t.name}\n  ${msg}`);
      }
    }
  }

  const durationMs = performance.now() - t0;
  outLines.push("");
  outLines.push(` ${totalPassed} pass`);
  outLines.push(` ${totalFailed} fail`);
  outLines.push(`Ran ${totalPassed + totalFailed} tests across ${testFiles.length} file(s). [${durationMs.toFixed(1)}ms]`);

  return {
    passed: totalPassed,
    failed: totalFailed,
    total: totalPassed + totalFailed,
    durationMs,
    stdout: outLines.join("\n") + "\n",
    stderr: errLines.length > 0 ? errLines.join("\n") + "\n" : "",
    exitCode: totalFailed === 0 ? 0 : 1,
    cases: allCases,
  };
}

export async function runVfsScript(
  fs: IFileSystem,
  scriptPath: string,
): Promise<{ stdout: string; stderr: string; exitCode: number }> {
  const files = await snapshotVfsFiles(fs);
  const absPath = scriptPath.startsWith("/") ? scriptPath : `/workspace/${scriptPath}`;
  if (!(absPath in files)) {
    return { stdout: "", stderr: `bun run: file not found: ${scriptPath}\n`, exitCode: 1 };
  }
  const bundled = await bundleVirtualEntry(absPath, files);
  if (!bundled.ok) {
    return { stdout: "", stderr: `Compile error:\n${bundled.error}\n`, exitCode: 1 };
  }
  const out: string[] = [];
  const err: string[] = [];
  const capturedConsole = {
    log: (...args: unknown[]) => out.push(args.map((a) => (typeof a === "string" ? a : fmt(a))).join(" ")),
    warn: (...args: unknown[]) => err.push(args.map((a) => (typeof a === "string" ? a : fmt(a))).join(" ")),
    error: (...args: unknown[]) => err.push(args.map((a) => (typeof a === "string" ? a : fmt(a))).join(" ")),
  };
  try {
    const mod = { exports: {} };
    const runner = new Function("module", "exports", "__VFS_TEST_API__", "console", bundled.code);
    await runner(mod, mod.exports, {}, capturedConsole);
    return {
      stdout: out.length ? out.join("\n") + "\n" : "",
      stderr: err.length ? err.join("\n") + "\n" : "",
      exitCode: 0,
    };
  } catch (e) {
    const msg = e instanceof Error ? e.stack || e.message : String(e);
    return {
      stdout: out.length ? out.join("\n") + "\n" : "",
      stderr: (err.length ? err.join("\n") + "\n" : "") + msg + "\n",
      exitCode: 1,
    };
  }
}
