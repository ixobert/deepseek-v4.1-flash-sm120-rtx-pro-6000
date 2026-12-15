import { randomBytes } from "node:crypto";
import { mkdirSync, unlinkSync, writeFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import type { Credential, CredentialStore } from "@earendil-works/pi-ai";
import {
  createAgentSession,
  createExtensionRuntime,
  ModelRuntime,
  SessionManager,
  SettingsManager,
  type ResourceLoader,
} from "@earendil-works/pi-coding-agent";
import type { ThinkingLevel } from "@earendil-works/pi-agent-core";
import {
  diffServerMetrics,
  round2,
  scrapeServerMetrics,
  TurnRecorder,
} from "./metrics.ts";
import { buildBigSystemPrompt } from "./system-prompt.ts";
import { runVfsTests } from "./vfs-runner.ts";
import { createVirtualWorkspaceEnv, WORKSPACE_CWD } from "./vfs-tools.ts";
import {
  CODING_JOB_PROMPT,
  HIDDEN_GRADER_TEST_SOURCE,
  INITIAL_WORKSPACE_FILES,
} from "./workspace.ts";

interface CliArgs {
  url: string;
  model: string;
  apiKey: string;
  thinking: ThinkingLevel;
  temperature?: number;
  topP?: number;
  maxOutputTokens: number;
  maxTurns: number;
  timeoutSeconds: number;
  systemChars: number;
  warmPrefix: boolean;
  verbose: boolean;
  emitMetrics: boolean;
  selfTest: boolean;
  receiptPath: string | null;
}

function parseArgs(argv: string[]): CliArgs {
  const args: CliArgs = {
    url: "http://127.0.0.1:8002",
    model: "current",
    apiKey: "ds-local",
    thinking: "medium",
    temperature: undefined,
    topP: undefined,
    maxOutputTokens: 16384,
    maxTurns: 28,
    timeoutSeconds: 240,
    systemChars: 54_000,
    warmPrefix: false,
    verbose: false,
    emitMetrics: false,
    selfTest: false,
    receiptPath: null,
  };

  for (let i = 0; i < argv.length; i++) {
    const flag = argv[i]!;
    const next = () => {
      const val = argv[++i];
      if (val === undefined) throw new Error(`Missing value for ${flag}`);
      return val;
    };
    switch (flag) {
      case "--url":
        args.url = next().replace(/\/+$/, "").replace(/\/v1$/, "");
        break;
      case "--model":
        args.model = next();
        break;
      case "--api-key":
        args.apiKey = next();
        break;
      case "--thinking":
      case "--effort":
        args.thinking = next() as ThinkingLevel;
        break;
      case "--temperature":
        args.temperature = Number(next());
        break;
      case "--top-p":
        args.topP = Number(next());
        break;
      case "--greedy":
        args.temperature = 0;
        args.topP = 1;
        break;
      case "--max-output-tokens":
        args.maxOutputTokens = Number(next());
        break;
      case "--max-turns":
        args.maxTurns = Number(next());
        break;
      case "--timeout":
        args.timeoutSeconds = Number(next());
        break;
      case "--system-chars":
        args.systemChars = Number(next());
        break;
      case "--warm-prefix":
        args.warmPrefix = true;
        break;
      case "--verbose":
      case "-v":
        args.verbose = true;
        break;
      case "--emit-metrics":
        args.emitMetrics = true;
        break;
      case "--receipt":
        args.receiptPath = next();
        break;
      case "--self-test":
        args.selfTest = true;
        break;
      case "--help":
      case "-h":
        console.log(`Usage: bun run src/index.ts [options]

Options:
  --url <url>                Server base URL (default: http://127.0.0.1:8002)
  --model <id>               Model ID (default: current)
  --api-key <key>            API key (default: ds-local)
  --thinking <level>         off|minimal|low|medium|high|xhigh (default: medium)
  --temperature <n>          Optional sampling temperature
  --top-p <n>                Optional nucleus top_p
  --greedy                   Shortcut for --temperature 0 --top-p 1
  --max-output-tokens <n>    Per-turn output token cap (default: 16384)
  --max-turns <n>            Maximum agent turns (default: 28)
  --timeout <sec>            Overall benchmark wall timeout in seconds (default: 240)
  --system-chars <n>         Approx target chars for system prompt (default: 54000)
  --warm-prefix              Use static session salt (allows Turn 1 KV prefix hit)
  --verbose, -v              Print tool call names & summaries live
  --emit-metrics             Emit METRIC key=value lines for autoresearch
  --receipt <path>           Optionally write JSON receipt to path (default: none — zero files left behind)
`);
        process.exit(0);
      default:
        throw new Error(`Unknown option: ${flag}`);
    }
  }
  return args;
}

async function runSelfTest(): Promise<void> {
  const env = createVirtualWorkspaceEnv(INITIAL_WORKSPACE_FILES);
  const res = await env.bash.exec("bun test");
  if (!res.stdout.includes("3 pass") || !res.stdout.includes("5 fail")) {
    throw new Error(`Self-test unexpected bun test output:\n${res.stdout}\n${res.stderr}`);
  }
  console.log("self-test OK: compiled binary runs just-bash + in-memory Bun.build VFS tests cleanly.");
}

async function fetchHealth(baseUrl: string): Promise<Record<string, unknown> | null> {
  try {
    const resp = await fetch(`${baseUrl}/health`, { signal: AbortSignal.timeout(4000) });
    if (!resp.ok) return null;
    return (await resp.json()) as Record<string, unknown>;
  } catch {
    return null;
  }
}

function fmtOpt(v: number | null, suffix = ""): string {
  return v === null ? "n/a" : `${v.toFixed(1)}${suffix}`;
}

async function main(): Promise<number> {
  const args = parseArgs(process.argv.slice(2));
  if (args.selfTest) {
    await runSelfTest();
    return 0;
  }
  const health = await fetchHealth(args.url);
  if (!health) {
    console.warn(`WARN: ${args.url}/health did not respond; continuing with ${args.url}/v1/responses...`);
  }

  const sessionSalt = args.warmPrefix
    ? "static-warm-session-v1"
    : `cold-${Date.now().toString(36)}-${randomBytes(4).toString("hex")}`;
  const systemPrompt = buildBigSystemPrompt({
    sessionSalt,
    targetApproxChars: args.systemChars,
  });

  console.log("=== Pi + just-bash Agentic Coding Benchmark (ChronoFlow DAG Scheduler) ===");
  console.log(
    `  endpoint=${args.url}/v1  model=${args.model}  thinking=${args.thinking}` +
      `  temp=${args.temperature ?? "default"}  max_turns=${args.maxTurns}`,
  );
  if (health) {
    console.log(`  server_engine=${health.engine_mode ?? "unknown"}  server_model=${health.model ?? "unknown"}`);
  }
  console.log(
    `  system_prompt_chars=${systemPrompt.length}  mode=${args.warmPrefix ? "warm-prefix" : "cold-prefill-turn1"}  vfs_files=${Object.keys(INITIAL_WORKSPACE_FILES).length}`,
  );
  console.log("");

  // 1. Create isolated in-memory virtual filesystem + Pi tool definitions backed by just-bash
  const env = createVirtualWorkspaceEnv(INITIAL_WORKSPACE_FILES);

  // 2. Configure Pi ModelRuntime purely in memory (zero auth/models/session files on disk)
  const credMap = new Map<string, Credential>();
  const inMemoryCredentials: CredentialStore = {
    async read(providerId) {
      return credMap.get(providerId);
    },
    async list() {
      return Array.from(credMap.entries()).map(([providerId, c]) => ({ providerId, type: c.type }));
    },
    async modify(providerId, fn) {
      const next = await fn(credMap.get(providerId));
      if (next !== undefined) credMap.set(providerId, next);
      return credMap.get(providerId);
    },
    async delete(providerId) {
      credMap.delete(providerId);
    },
  };

  const modelRuntime = await ModelRuntime.create({
    credentials: inMemoryCredentials,
    modelsPath: null,
    refreshOnCreate: false,
  });

  modelRuntime.registerProvider("ds-bench", {
    baseUrl: `${args.url}/v1`,
    apiKey: args.apiKey,
    api: "openai-responses",
    models: [
      {
        id: args.model,
        name: args.model,
        reasoning: true,
        input: ["text"],
        contextWindow: 1_048_576,
        maxTokens: args.maxOutputTokens,
        cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
      },
    ],
  });

  const model = modelRuntime.getModel("ds-bench", args.model);
  if (!model) {
    throw new Error(`Failed to resolve registered model ds-bench/${args.model}`);
  }

  // 3. Fully controlled ResourceLoader (zero host extensions/skills/AGENTS.md leakage)
  const resourceLoader: ResourceLoader = {
    getExtensions: () => ({ extensions: [], errors: [], runtime: createExtensionRuntime() }),
    getSkills: () => ({ skills: [], diagnostics: [] }),
    getPrompts: () => ({ prompts: [], diagnostics: [] }),
    getThemes: () => ({ themes: [], diagnostics: [] }),
    getAgentsFiles: () => ({ agentsFiles: [] }),
    getSystemPrompt: () => systemPrompt,
    getSystemPromptSource: () => undefined,
    getAppendSystemPrompt: () => [],
    getAppendSystemPromptSources: () => [],
    extendResources: () => {},
    reload: async () => {},
  };

  const settingsManager = SettingsManager.inMemory({
    compaction: { enabled: false },
    retry: { enabled: false, maxRetries: 0 },
  });

  const { session } = await createAgentSession({
    cwd: WORKSPACE_CWD,
    agentDir: "/nonexistent-pi-coding-bench-in-memory",
    model,
    thinkingLevel: args.thinking,
    modelRuntime,
    resourceLoader,
    noTools: "builtin",
    customTools: env.tools,
    sessionManager: SessionManager.inMemory(WORKSPACE_CWD),
    settingsManager,
  });

  const recorder = new TurnRecorder();
  const origStreamFn = session.agent.streamFunction;
  const wrappedStreamFn: typeof origStreamFn = async (m, context, options) => {
    const turn = recorder.beginTurn();
    const prevOnProvider = options?.onProviderStreamEvent;
    const mergedOptions = {
      ...options,
      ...(args.temperature !== undefined ? { temperature: args.temperature } : {}),
      ...(args.topP !== undefined
        ? { samplingParams: { ...(options?.samplingParams ?? {}), top_p: args.topP } }
        : {}),
      onProviderStreamEvent: async (ev: unknown, evModel: typeof m) => {
        turn.onProviderEvent(ev);
        if (prevOnProvider) await prevOnProvider(ev, evModel);
      },
    };
    const stream = await origStreamFn(m, context, mergedOptions);
    turn.observeStream(stream);
    return stream;
  };
  session.agent.streamFunction = wrappedStreamFn;

  const toolStartTimes = new Map<string, { name: string; startedAt: number }>();
  let hitMaxTurns = false;
  let timedOut = false;
  let errorMessage: string | null = null;
  let completedTurns = 0;

  const unsub = session.subscribe((ev) => {
    if (ev.type === "tool_execution_start") {
      toolStartTimes.set(ev.toolCallId, { name: ev.toolName, startedAt: performance.now() });
      if (args.verbose) {
        const argPreview = JSON.stringify(ev.args ?? {}).slice(0, 110);
        console.log(`    [tool] ${ev.toolName}(${argPreview})`);
      }
    } else if (ev.type === "tool_execution_end") {
      const info = toolStartTimes.get(ev.toolCallId);
      toolStartTimes.delete(ev.toolCallId);
      const dt = info ? performance.now() - info.startedAt : 0;
      recorder.recordToolExec(ev.toolName, dt, Boolean(ev.isError));
      // Remove any temp spill file Pi's bash tool might create for >50KB output
      const spillPath = (ev.result as any)?.details?.fullOutputPath;
      if (typeof spillPath === "string") {
        try {
          unlinkSync(spillPath);
        } catch {
          // ignore
        }
      }
    } else if (ev.type === "turn_end") {
      completedTurns += 1;
      const latest = recorder.turns[recorder.turns.length - 1];
      if (latest) {
        const toolsStr = latest.toolCalls.length > 0 ? latest.toolCalls.join(",") : "(final text)";
        const decStr = latest.decodeTps !== null ? `${latest.decodeTps.toFixed(1)}` : "buf";
        const thinkStr = latest.thinkingTps !== null ? ` think=${latest.thinkingTps.toFixed(1)}` : "";
        const outStr = latest.visibleOutputTps !== null ? ` out=${latest.visibleOutputTps.toFixed(1)}` : "";
        const peakStr = latest.peakWindowTps !== null ? ` peak=${latest.peakWindowTps.toFixed(1)}` : "";
        const prefillStr =
          latest.turn === 1 && latest.prefillTps !== null
            ? ` prefill=${latest.prefillTps.toFixed(0)} tok/s`
            : "";
        console.log(
          `  turn ${String(latest.turn).padStart(2, " ")} | ctx=${latest.contextTokensUsed} (in=${latest.promptTokens}, cached=${latest.cachedTokens} ${latest.cacheHitPct.toFixed(0)}%) | ` +
            `ttft=${latest.ttftMs.toFixed(0)}ms${prefillStr} | gen=${latest.outputTokens} (think=${latest.thinkingTokens}, out=${latest.visibleOutputTokens}) | ` +
            `tps=${decStr}${thinkStr}${outStr}${peakStr} | tools=${toolsStr}`,
        );
      }
      if (completedTurns >= args.maxTurns && latest && latest.toolCalls.length > 0 && !hitMaxTurns) {
        hitMaxTurns = true;
        void session.abort();
      }
    }
  });

  const metricsBefore = await scrapeServerMetrics(args.url);
  const tWallStart = performance.now();

  const wallTimer = setTimeout(() => {
    timedOut = true;
    void session.abort();
  }, args.timeoutSeconds * 1000);

  try {
    await session.prompt(CODING_JOB_PROMPT);
  } catch (e) {
    errorMessage = e instanceof Error ? e.message : String(e);
  } finally {
    clearTimeout(wallTimer);
    unsub();
    session.dispose();
  }

  const wallSeconds = (performance.now() - tWallStart) / 1000;
  const metricsAfter = await scrapeServerMetrics(args.url);
  const serverDelta = diffServerMetrics(metricsBefore, metricsAfter);
  const summary = recorder.summarize(wallSeconds, serverDelta, model.contextWindow);

  // 4. Grade the final in-memory virtual filesystem!
  //    a) Run the workspace's own visible tests (including any tests the agent added)
  const agentVisibleResult = await runVfsTests(env.fs);
  //    b) Run original baseline visible tests (prevents test weakening!)
  const origVisibleResult = await runVfsTests(env.fs, {
    entryFiles: ["/workspace/__grader__/original_visible.test.ts"],
    extraFiles: {
      "/workspace/__grader__/original_visible.test.ts": INITIAL_WORKSPACE_FILES["/workspace/tests/scheduler.test.ts"]!,
    },
  });
  //    c) Run hidden comprehensive verification test suite
  const hiddenResult = await runVfsTests(env.fs, {
    entryFiles: ["/workspace/__grader__/hidden_verify.test.ts"],
    extraFiles: {
      "/workspace/__grader__/hidden_verify.test.ts": HIDDEN_GRADER_TEST_SOURCE,
    },
  });

  const finalWorks =
    agentVisibleResult.failed === 0 &&
    agentVisibleResult.passed > 0 &&
    origVisibleResult.failed === 0 &&
    origVisibleResult.passed > 0 &&
    hiddenResult.failed === 0 &&
    hiddenResult.passed > 0;

  console.log("\n=== Benchmark Results ===");
  console.log(
    `  Final Verdict       : ${finalWorks ? "PASS (all visible + original + hidden tests passed)" : "FAIL"}` +
      (hitMaxTurns ? " [hit max-turns]" : "") +
      (timedOut ? " [timed out]" : "") +
      (errorMessage ? ` [error: ${errorMessage}]` : ""),
  );
  console.log(
    `  Tests               : agent_visible=${agentVisibleResult.passed}/${agentVisibleResult.total}` +
      `  orig_visible=${origVisibleResult.passed}/${origVisibleResult.total}` +
      `  hidden_grader=${hiddenResult.passed}/${hiddenResult.total}`,
  );
  console.log(
    `  Timing Breakdown    : wall=${summary.wallSeconds.toFixed(2)}s  llm=${summary.llmSeconds.toFixed(2)}s` +
      `  prefill=${summary.prefillSeconds.toFixed(2)}s  decode=${summary.decodeSeconds.toFixed(2)}s` +
      ` (think=${summary.thinkingSeconds.toFixed(2)}s, out=${summary.visibleOutputSeconds.toFixed(2)}s)` +
      `  tools=${summary.toolExecSeconds.toFixed(3)}s`,
  );
  console.log(
    `  Context Window      : max_used=${summary.maxContextTokensUsed.toLocaleString()} tok` +
      ` (${summary.maxContextUtilizationPct.toFixed(2)}% of ${summary.modelContextWindow.toLocaleString()})` +
      `  max_prompt=${summary.maxPromptTokens.toLocaleString()}  final_ctx=${summary.finalContextTokens.toLocaleString()}`,
  );
  console.log(
    `  Turns & Tools       : turns=${summary.turns} (buffered=${summary.bufferedTurns})` +
      `  tool_calls=${summary.toolCallsTotal} (errors=${summary.toolErrors})` +
      `  by_tool=${JSON.stringify(summary.toolCallsByName)}`,
  );
  console.log(
    `  Prefill (Turn 1)    : tokens=${summary.coldPrefillTokens.toLocaleString()} (cached=${summary.coldPrefillCachedTokens.toLocaleString()}, uncached=${summary.coldPrefillUncachedTokens.toLocaleString()})` +
      `  TTFT=${fmtOpt(summary.coldTtftMs, "ms")}  cold_prefill=${fmtOpt(summary.coldPrefillTps, " tok/s")}`,
  );
  console.log(
    `  Prefill (Warm 2..N) : warm_turns=${summary.warmTurns}  warm_cache_hit=${summary.warmCacheHitPct.toFixed(1)}%` +
      `  overall_cache_hit=${summary.overallCacheHitPct.toFixed(1)}%` +
      `  warm_TTFT(mean/p50/max)=${fmtOpt(summary.warmTtftMeanMs, "ms")}/${fmtOpt(summary.warmTtftP50Ms, "ms")}/${fmtOpt(summary.warmTtftMaxMs, "ms")}`,
  );
  console.log(
    `  Token Totals        : generated=${summary.totalGeneratedTokens.toLocaleString()}` +
      `  thinking=${summary.totalThinkingTokens.toLocaleString()} (${summary.thinkingTokenSharePct.toFixed(1)}%)` +
      `  output_only=${summary.totalVisibleOutputTokens.toLocaleString()}` +
      `  prompt_sum=${summary.totalPromptTokens.toLocaleString()} (cached=${summary.totalCachedTokens.toLocaleString()}, uncached=${summary.totalUncachedPromptTokens.toLocaleString()})`,
  );
  console.log(
    `  Decode TPS (Total)  : accurate=${fmtOpt(summary.accurateDecodeTps, " tok/s")}` +
      `  max_turn=${fmtOpt(summary.maxTurnDecodeTps, " tok/s")}` +
      `  peak_500ms=${fmtOpt(summary.peakWindowDecodeTps, " tok/s")}`,
  );
  console.log(
    `  TPS (Thinking Only) : accurate=${fmtOpt(summary.accurateThinkingTps, " tok/s")}` +
      `  max_turn=${fmtOpt(summary.maxTurnThinkingTps, " tok/s")}` +
      `  peak_500ms=${fmtOpt(summary.peakThinkingWindowTps, " tok/s")}`,
  );
  console.log(
    `  TPS (Output Only)   : phase_accurate=${fmtOpt(summary.accurateVisibleOutputTps, " tok/s")}` +
      `  max_turn=${fmtOpt(summary.maxTurnVisibleOutputTps, " tok/s")}` +
      `  peak_500ms=${fmtOpt(summary.peakVisibleWindowTps, " tok/s")}` +
      `  eff_decode=${fmtOpt(summary.effectiveVisibleOutputDecodeTps, " tok/s")}` +
      `  eff_llm=${summary.effectiveVisibleOutputLlmTps.toFixed(1)} tok/s`,
  );
  console.log(
    `  End-to-End & ITL    : llm_e2e=${summary.llmE2eTps.toFixed(1)} tok/s  wall_e2e=${summary.wallE2eTps.toFixed(1)} tok/s` +
      `  ITL(mean/p50/p95)=${fmtOpt(summary.itlMeanMs, "ms")}/${fmtOpt(summary.itlP50Ms, "ms")}/${fmtOpt(summary.itlP95Ms, "ms")}`,
  );
  if (serverDelta) {
    console.log(
      `  Server /metrics     : prompt=${serverDelta.promptTokens}  gen=${serverDelta.generationTokens}` +
        `  cache_hits=${serverDelta.prefixCacheHits}/${serverDelta.prefixCacheQueries}` +
        `  spec_acc_len=${fmtOpt(serverDelta.specMeanAcceptedPerStep, " tok/step")} (${fmtOpt(serverDelta.specAcceptanceRate, "%")} of ${serverDelta.specDraftTokens} draft toks)`,
    );
  }

  if (!finalWorks) {
    const failedCases = [
      ...agentVisibleResult.cases.filter((c) => !c.passed).map((c) => `[visible] ${c.name}: ${c.error}`),
      ...origVisibleResult.cases.filter((c) => !c.passed).map((c) => `[orig] ${c.name}: ${c.error}`),
      ...hiddenResult.cases.filter((c) => !c.passed).map((c) => `[hidden] ${c.name}: ${c.error}`),
    ];
    if (failedCases.length > 0) {
      console.log("\n  Failed Checks:");
      for (const f of failedCases) console.log(`    - ${f}`);
    }
  }

  if (args.receiptPath) {
    const nowDate = new Date();
    const pad = (n: number) => String(n).padStart(2, "0");
    const stamp = `${nowDate.getFullYear()}${pad(nowDate.getMonth() + 1)}${pad(nowDate.getDate())}-${pad(nowDate.getHours())}${pad(nowDate.getMinutes())}${pad(nowDate.getSeconds())}`;
    const receiptPath = resolve(args.receiptPath);
    mkdirSync(dirname(receiptPath), { recursive: true });
    const receipt = {
      timestamp: stamp,
      url: args.url,
      model: args.model,
      thinking: args.thinking,
      temperature: args.temperature ?? null,
      topP: args.topP ?? null,
      warmPrefix: args.warmPrefix,
      systemPromptChars: systemPrompt.length,
      health,
      hitMaxTurns,
      timedOut,
      errorMessage,
      finalWorks,
      verification: {
        agentVisible: {
          passed: agentVisibleResult.passed,
          failed: agentVisibleResult.failed,
          total: agentVisibleResult.total,
          cases: agentVisibleResult.cases,
        },
        originalVisible: {
          passed: origVisibleResult.passed,
          failed: origVisibleResult.failed,
          total: origVisibleResult.total,
          cases: origVisibleResult.cases,
        },
        hiddenGrader: {
          passed: hiddenResult.passed,
          failed: hiddenResult.failed,
          total: hiddenResult.total,
          cases: hiddenResult.cases,
        },
      },
      summary,
      turns: recorder.turns,
      toolExecs: recorder.toolExecs,
    };
    writeFileSync(receiptPath, JSON.stringify(receipt, null, 2) + "\n");
    console.log(`\n  Receipt saved       : ${receiptPath}`);
  }

  if (args.emitMetrics) {
    const emit = (k: string, v: number | null | undefined) => {
      if (v !== null && v !== undefined && Number.isFinite(v)) {
        console.log(`METRIC ${k}=${v}`);
      }
    };
    emit("decode_tps", summary.accurateDecodeTps ?? summary.llmE2eTps);
    emit("max_turn_decode_tps", summary.maxTurnDecodeTps);
    emit("peak_window_tps", summary.peakWindowDecodeTps);
    emit("thinking_tps", summary.accurateThinkingTps);
    emit("output_only_tps", summary.accurateVisibleOutputTps);
    emit("eff_output_tps", summary.effectiveVisibleOutputDecodeTps);
    emit("cold_prefill_tps", summary.coldPrefillTps);
    emit("cold_ttft_ms", summary.coldTtftMs);
    emit("warm_ttft_p50_ms", summary.warmTtftP50Ms);
    emit("warm_cache_hit_pct", summary.warmCacheHitPct);
    emit("llm_e2e_tps", summary.llmE2eTps);
    emit("wall_e2e_tps", summary.wallE2eTps);
    emit("itl_mean_ms", summary.itlMeanMs);
    emit("max_ctx_tokens", summary.maxContextTokensUsed);
    emit("thinking_tokens", summary.totalThinkingTokens);
    emit("output_only_tokens", summary.totalVisibleOutputTokens);
    emit("turns", summary.turns);
    emit("wall_s", summary.wallSeconds);
    emit("final_works", finalWorks ? 1 : 0);
    if (serverDelta?.specMeanAcceptedPerStep !== null && serverDelta?.specMeanAcceptedPerStep !== undefined) {
      emit("spec_acc_len", serverDelta.specMeanAcceptedPerStep);
    }
  }

  return finalWorks ? 0 : 1;
}

main()
  .then((code) => process.exit(code))
  .catch((err) => {
    console.error(err);
    process.exit(1);
  });
