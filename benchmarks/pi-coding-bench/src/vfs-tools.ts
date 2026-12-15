import {
  createBashToolDefinition,
  createEditToolDefinition,
  createReadToolDefinition,
  createWriteToolDefinition,
  type BashOperations,
  type EditOperations,
  type ReadOperations,
  type ToolDefinition,
  type WriteOperations,
} from "@earendil-works/pi-coding-agent";
import { Bash, defineCommand, type IFileSystem } from "just-bash";
import { runVfsScript, runVfsTests } from "./vfs-runner.ts";

export const WORKSPACE_CWD = "/workspace";

function normalizeVfsPath(p: string): string {
  const parts = p.split("/");
  const norm: string[] = [];
  for (const seg of parts) {
    if (!seg || seg === ".") continue;
    if (seg === "..") norm.pop();
    else norm.push(seg);
  }
  return "/" + norm.join("/");
}

function createVirtualBunCommand() {
  return defineCommand("bun", async (args, ctx) => {
    const sub = args[0];
    if (!sub || sub === "--version" || sub === "-v") {
      return { stdout: "1.4.5 (virtual-vfs)\n", stderr: "", exitCode: 0 };
    }
    if (sub === "test") {
      const rest = args.slice(1).filter((a) => !a.startsWith("-"));
      let filter: string | undefined;
      let entryFiles: string[] | undefined;
      const tIdx = args.indexOf("-t");
      if (tIdx >= 0 && args[tIdx + 1]) {
        filter = args[tIdx + 1];
      } else if (rest.length > 0) {
        const maybePath = normalizeVfsPath(rest[0]!.startsWith("/") ? rest[0]! : `${ctx.cwd}/${rest[0]!}`);
        if (await ctx.fs.exists(maybePath)) {
          entryFiles = [maybePath];
        } else {
          filter = rest[0];
        }
      }
      const res = await runVfsTests(ctx.fs, { entryFiles, filter });
      return { stdout: res.stdout, stderr: res.stderr, exitCode: res.exitCode };
    }
    if (sub === "run") {
      const target = args[1];
      if (!target) {
        return { stdout: "", stderr: "Usage: bun run <file.ts>\n", exitCode: 1 };
      }
      if (target === "test") {
        const res = await runVfsTests(ctx.fs);
        return { stdout: res.stdout, stderr: res.stderr, exitCode: res.exitCode };
      }
      const abs = normalizeVfsPath(target.startsWith("/") ? target : `${ctx.cwd}/${target}`);
      return await runVfsScript(ctx.fs, abs);
    }
    if (sub === "-e" || sub === "--eval") {
      const code = args[1] ?? "";
      const inlinePath = "/workspace/__eval__.ts";
      await ctx.fs.writeFile(inlinePath, code);
      try {
        return await runVfsScript(ctx.fs, inlinePath);
      } finally {
        try {
          await ctx.fs.rm(inlinePath);
        } catch {
          // ignore
        }
      }
    }
    if (sub.endsWith(".ts") || sub.endsWith(".js")) {
      const abs = normalizeVfsPath(sub.startsWith("/") ? sub : `${ctx.cwd}/${sub}`);
      return await runVfsScript(ctx.fs, abs);
    }
    return {
      stdout: "",
      stderr: `Unsupported virtual bun subcommand: ${sub}. Supported: bun test [file|filter], bun run <file>, bun -e <code>\n`,
      exitCode: 1,
    };
  });
}

export interface VirtualWorkspaceEnv {
  bash: Bash;
  fs: IFileSystem;
  cwd: string;
  tools: ToolDefinition[];
}

export function createVirtualWorkspaceEnv(initialFiles: Record<string, string>): VirtualWorkspaceEnv {
  const bunCmd = createVirtualBunCommand();
  const bash = new Bash({
    cwd: WORKSPACE_CWD,
    files: initialFiles,
    customCommands: [bunCmd],
    env: {
      HOME: "/workspace",
      USER: "dev",
      NODE_ENV: "test",
    },
    executionLimits: {
      maxCallDepth: 64,
      maxCommandCount: 5000,
      maxLoopIterations: 10000,
    },
  });

  const fs = bash.fs;

  const ensureReadableFile = async (absPath: string): Promise<string> => {
    const norm = normalizeVfsPath(absPath);
    if (!(await fs.exists(norm))) {
      const err = new Error(`ENOENT: no such file or directory, open '${norm}'`) as NodeJS.ErrnoException;
      err.code = "ENOENT";
      throw err;
    }
    const st = await fs.stat(norm);
    if (st.isDirectory) {
      const err = new Error(`EISDIR: illegal operation on a directory, read '${norm}'`) as NodeJS.ErrnoException;
      err.code = "EISDIR";
      throw err;
    }
    return norm;
  };

  const readOps: ReadOperations = {
    access: async (absPath) => {
      await ensureReadableFile(absPath);
    },
    readFile: async (absPath) => {
      const norm = await ensureReadableFile(absPath);
      const bytes = await fs.readFileBuffer(norm);
      return Buffer.from(bytes);
    },
    detectImageMimeType: async () => null,
  };

  const editOps: EditOperations = {
    access: async (absPath) => {
      await ensureReadableFile(absPath);
    },
    readFile: async (absPath) => {
      const norm = await ensureReadableFile(absPath);
      const bytes = await fs.readFileBuffer(norm);
      return Buffer.from(bytes);
    },
    writeFile: async (absPath, content) => {
      const norm = normalizeVfsPath(absPath);
      await fs.writeFile(norm, content);
    },
  };

  const writeOps: WriteOperations = {
    mkdir: async (dir) => {
      const norm = normalizeVfsPath(dir);
      await fs.mkdir(norm, { recursive: true });
    },
    writeFile: async (absPath, content) => {
      const norm = normalizeVfsPath(absPath);
      const parent = norm.replace(/\/[^/]*$/, "") || "/";
      if (parent !== "/") {
        await fs.mkdir(parent, { recursive: true });
      }
      await fs.writeFile(norm, content);
    },
  };

  const bashOps: BashOperations = {
    exec: async (command, cwd, { onData, signal, timeout }) => {
      if (signal?.aborted) {
        throw new Error("aborted");
      }
      const controller = new AbortController();
      const onOuterAbort = () => controller.abort();
      signal?.addEventListener("abort", onOuterAbort, { once: true });

      let timer: ReturnType<typeof setTimeout> | undefined;
      let timedOut = false;
      if (timeout !== undefined && Number.isFinite(timeout) && timeout > 0) {
        timer = setTimeout(() => {
          timedOut = true;
          controller.abort();
        }, timeout * 1000);
      }

      try {
        const res = await bash.exec(command, {
          cwd: normalizeVfsPath(cwd || WORKSPACE_CWD),
          signal: controller.signal,
        });
        if (res.stdout) onData(Buffer.from(res.stdout, "utf-8"));
        if (res.stderr) onData(Buffer.from(res.stderr, "utf-8"));
        if (timedOut) {
          throw new Error(`timeout:${timeout}`);
        }
        return { exitCode: res.exitCode };
      } catch (e) {
        if (timedOut) throw new Error(`timeout:${timeout}`);
        if (signal?.aborted) throw new Error("aborted");
        const msg = e instanceof Error ? e.message : String(e);
        onData(Buffer.from(`${msg}\n`, "utf-8"));
        return { exitCode: 1 };
      } finally {
        if (timer) clearTimeout(timer);
        signal?.removeEventListener("abort", onOuterAbort);
      }
    },
  };

  const tools: ToolDefinition[] = [
    createReadToolDefinition(WORKSPACE_CWD, { operations: readOps }),
    createBashToolDefinition(WORKSPACE_CWD, { operations: bashOps, exposeSessionEnvironment: false } as any),
    createEditToolDefinition(WORKSPACE_CWD, { operations: editOps }),
    createWriteToolDefinition(WORKSPACE_CWD, { operations: writeOps }),
  ];

  return { bash, fs, cwd: WORKSPACE_CWD, tools };
}
