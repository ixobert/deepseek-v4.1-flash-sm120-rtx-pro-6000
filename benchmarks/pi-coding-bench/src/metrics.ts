import type { AssistantMessage, AssistantMessageEventStream } from "@earendil-works/pi-ai";

export interface TurnMetrics {
  turn: number;
  promptTokens: number;
  cachedTokens: number;
  uncachedTokens: number;
  cacheHitPct: number;
  /** Total generated tokens (thinkingTokens + visibleOutputTokens). */
  outputTokens: number;
  /** Thinking / reasoning tokens generated on this turn. */
  thinkingTokens: number;
  /** Non-thinking output tokens (visible text + tool-call tokens). */
  visibleOutputTokens: number;
  /** Peak context occupancy on this turn: promptTokens + outputTokens. */
  contextTokensUsed: number;
  ttftMs: number;
  ttftBuffered: boolean;
  firstDeltaType: string | null;
  decodeMs: number;
  thinkingMs: number;
  visibleOutputMs: number;
  e2eMs: number;
  prefillTps: number | null;
  /** Accurate decode TPS across all generated tokens (thinking + visible output). */
  decodeTps: number | null;
  /** Decode TPS during the thinking phase only (thinkingTokens / thinkingS). */
  thinkingTps: number | null;
  /** Decode TPS during the non-thinking output phase only (visibleOutputTokens / visibleOutputS). */
  visibleOutputTps: number | null;
  /** Peak sustained 500ms sliding-window TPS across streamed tokens. */
  peakWindowTps: number | null;
  /** Peak sustained 500ms sliding-window TPS during thinking phase. */
  peakThinkingWindowTps: number | null;
  /** Peak sustained 500ms sliding-window TPS during visible text phase. */
  peakVisibleWindowTps: number | null;
  e2eTps: number;
  itlMs: number | null;
  streamingDeltas: number;
  thinkingDeltas: number;
  visibleTextDeltas: number;
  toolCalls: string[];
  stopReason: string;
}

export interface ToolExecMetrics {
  turn: number;
  toolName: string;
  durationMs: number;
  isError: boolean;
}

export interface ServerMetricsSnapshot {
  promptTokensTotal?: number;
  generationTokensTotal?: number;
  prefixCacheQueriesTotal?: number;
  prefixCacheHitsTotal?: number;
  specDraftsTotal?: number;
  specDraftTokensTotal?: number;
  specAcceptedTokensTotal?: number;
}

export interface ServerMetricsDelta {
  promptTokens: number;
  generationTokens: number;
  prefixCacheQueries: number;
  prefixCacheHits: number;
  specDrafts: number;
  specDraftTokens: number;
  specAcceptedTokens: number;
  specAcceptanceRate: number | null;
  specMeanAcceptedPerStep: number | null;
}

export interface BenchmarkSummary {
  turns: number;
  bufferedTurns: number;
  wallSeconds: number;
  llmSeconds: number;
  prefillSeconds: number;
  decodeSeconds: number;
  thinkingSeconds: number;
  visibleOutputSeconds: number;
  toolExecSeconds: number;
  // Context window
  modelContextWindow: number;
  maxContextTokensUsed: number;
  maxPromptTokens: number;
  finalContextTokens: number;
  maxContextUtilizationPct: number;
  // Prefill
  coldPrefillTokens: number;
  coldPrefillCachedTokens: number;
  coldPrefillUncachedTokens: number;
  coldTtftMs: number | null;
  coldPrefillTps: number | null;
  warmTurns: number;
  warmTtftMeanMs: number | null;
  warmTtftP50Ms: number | null;
  warmTtftMaxMs: number | null;
  totalPromptTokens: number;
  totalCachedTokens: number;
  totalUncachedPromptTokens: number;
  overallCacheHitPct: number;
  warmCacheHitPct: number;
  // Token breakdown
  totalGeneratedTokens: number;
  totalThinkingTokens: number;
  totalVisibleOutputTokens: number;
  thinkingTokenSharePct: number;
  // Total decode TPS (thinking + visible output)
  accurateDecodeTps: number | null;
  maxTurnDecodeTps: number | null;
  peakWindowDecodeTps: number | null;
  // Thinking-only TPS
  accurateThinkingTps: number | null;
  maxTurnThinkingTps: number | null;
  peakThinkingWindowTps: number | null;
  // Output-only (non-thinking) TPS
  accurateVisibleOutputTps: number | null;
  maxTurnVisibleOutputTps: number | null;
  peakVisibleWindowTps: number | null;
  /** Visible output tokens divided by total decode time (reflects thinking overhead). */
  effectiveVisibleOutputDecodeTps: number | null;
  /** Visible output tokens divided by total LLM time (prefill + thinking + output). */
  effectiveVisibleOutputLlmTps: number;
  // End-to-end & ITL
  llmE2eTps: number;
  wallE2eTps: number;
  itlMeanMs: number | null;
  itlP50Ms: number | null;
  itlP95Ms: number | null;
  // Tools
  toolCallsTotal: number;
  toolCallsByName: Record<string, number>;
  toolErrors: number;
  serverMetricsDelta: ServerMetricsDelta | null;
}

export function round2(v: number): number {
  return Math.round(v * 100) / 100;
}

export function percentile(sortedValues: number[], p: number): number | null {
  if (sortedValues.length === 0) return null;
  const idx = Math.min(sortedValues.length - 1, Math.max(0, Math.ceil((p / 100) * sortedValues.length) - 1));
  return sortedValues[idx]!;
}

/**
 * Compute peak sustained token rate over a sliding time window (default 500ms, min 10 deltas)
 * from raw streaming SSE delta timestamps.
 */
export function computePeakWindowTps(timestampsMs: number[], minWindowMs = 500, minDeltas = 10): number | null {
  if (timestampsMs.length < minDeltas + 1) return null;
  let peak = 0;
  let left = 0;
  for (let right = minDeltas; right < timestampsMs.length; right++) {
    while (left < right - minDeltas && timestampsMs[right]! - timestampsMs[left + 1]! >= minWindowMs) {
      left++;
    }
    const dtMs = timestampsMs[right]! - timestampsMs[left]!;
    const count = right - left;
    if (dtMs >= minWindowMs && count >= minDeltas) {
      const rate = count / (dtMs / 1000);
      if (rate > peak) peak = rate;
    }
  }
  return peak > 0 ? round2(peak) : null;
}

export async function scrapeServerMetrics(baseUrl: string): Promise<ServerMetricsSnapshot | null> {
  try {
    const resp = await fetch(`${baseUrl.replace(/\/+$/, "")}/metrics`, {
      signal: AbortSignal.timeout(4000),
    });
    if (!resp.ok) return null;
    const text = await resp.text();
    const vals: Record<string, number> = {};
    for (const line of text.split("\n")) {
      if (!line || line.startsWith("#")) continue;
      const spaceIdx = line.lastIndexOf(" ");
      if (spaceIdx < 0) continue;
      const rawKey = line.slice(0, spaceIdx);
      const val = Number(line.slice(spaceIdx + 1).trim());
      if (!Number.isFinite(val)) continue;
      const baseKey = rawKey.split("{", 1)[0]!;
      vals[baseKey] = val;
    }
    return {
      promptTokensTotal: vals["vllm:prompt_tokens_total"],
      generationTokensTotal: vals["vllm:generation_tokens_total"],
      prefixCacheQueriesTotal: vals["vllm:prefix_cache_queries_total"],
      prefixCacheHitsTotal: vals["vllm:prefix_cache_hits_total"],
      specDraftsTotal: vals["vllm:spec_decode_num_drafts_total"],
      specDraftTokensTotal: vals["vllm:spec_decode_num_draft_tokens_total"],
      specAcceptedTokensTotal: vals["vllm:spec_decode_num_accepted_tokens_total"],
    };
  } catch {
    return null;
  }
}

export function diffServerMetrics(
  before: ServerMetricsSnapshot | null,
  after: ServerMetricsSnapshot | null,
): ServerMetricsDelta | null {
  if (!before || !after) return null;
  if (after.promptTokensTotal === undefined || before.promptTokensTotal === undefined) return null;

  const delta = (a?: number, b?: number) => Math.max(0, Math.round((a ?? 0) - (b ?? 0)));
  const specDrafts = delta(after.specDraftsTotal, before.specDraftsTotal);
  const specDraftTokens = delta(after.specDraftTokensTotal, before.specDraftTokensTotal);
  const specAcceptedTokens = delta(after.specAcceptedTokensTotal, before.specAcceptedTokensTotal);

  return {
    promptTokens: delta(after.promptTokensTotal, before.promptTokensTotal),
    generationTokens: delta(after.generationTokensTotal, before.generationTokensTotal),
    prefixCacheQueries: delta(after.prefixCacheQueriesTotal, before.prefixCacheQueriesTotal),
    prefixCacheHits: delta(after.prefixCacheHitsTotal, before.prefixCacheHitsTotal),
    specDrafts,
    specDraftTokens,
    specAcceptedTokens,
    specAcceptanceRate: specDraftTokens > 0 ? round2((100 * specAcceptedTokens) / specDraftTokens) : null,
    specMeanAcceptedPerStep: specDrafts > 0 ? round2((specAcceptedTokens + specDrafts) / specDrafts) : null,
  };
}

export class TurnRecorder {
  readonly turns: TurnMetrics[] = [];
  readonly toolExecs: ToolExecMetrics[] = [];
  private turnSeq = 0;

  beginTurn(): {
    turnNumber: number;
    onProviderEvent: (ev: unknown) => void;
    observeStream: (stream: AssistantMessageEventStream) => void;
  } {
    const turnNumber = ++this.turnSeq;
    const tStart = performance.now();
    let firstDeltaMs: number | null = null;
    let firstDeltaType: string | null = null;
    let firstThinkingMs: number | null = null;
    let lastThinkingMs: number | null = null;
    let thinkingDoneMs: number | null = null;
    let firstVisibleDeltaMs: number | null = null;
    let completedMs: number | null = null;
    let sawRawProviderEvents = false;
    let toolArgDeltas = 0;

    const allStreamingTimestamps: number[] = [];
    const thinkingTimestamps: number[] = [];
    const visibleTextTimestamps: number[] = [];

    let rawPromptTokens: number | null = null;
    let rawCachedTokens: number | null = null;
    let rawOutputTokens: number | null = null;
    let rawReasoningTokens: number | null = null;

    const onProviderEvent = (ev: unknown) => {
      if (!ev || typeof ev !== "object") return;
      const e = ev as Record<string, any>;
      const etype = typeof e.type === "string" ? e.type : "";
      if (!etype) return;
      sawRawProviderEvents = true;
      const now = performance.now();

      if (etype === "response.reasoning_summary_text.delta" || etype === "response.reasoning_text.delta") {
        if (firstDeltaMs === null) {
          firstDeltaMs = now;
          firstDeltaType = etype;
        }
        if (firstThinkingMs === null) firstThinkingMs = now;
        lastThinkingMs = now;
        allStreamingTimestamps.push(now);
        thinkingTimestamps.push(now);
      } else if (
        etype === "response.reasoning_summary_text.done" ||
        etype === "response.reasoning_text.done" ||
        (etype === "response.output_item.done" && e.item?.type === "reasoning")
      ) {
        if (thinkingDoneMs === null) thinkingDoneMs = now;
      } else if (etype === "response.output_text.delta") {
        if (firstDeltaMs === null) {
          firstDeltaMs = now;
          firstDeltaType = etype;
        }
        if (firstVisibleDeltaMs === null) firstVisibleDeltaMs = now;
        allStreamingTimestamps.push(now);
        visibleTextTimestamps.push(now);
      } else if (etype === "response.function_call_arguments.delta") {
        if (firstDeltaMs === null) {
          firstDeltaMs = now;
          firstDeltaType = etype;
        }
        if (firstVisibleDeltaMs === null) firstVisibleDeltaMs = now;
        toolArgDeltas += 1;
      } else if (etype === "response.completed" || etype === "response.incomplete") {
        completedMs = now;
        const usage = e.response?.usage;
        if (usage && typeof usage === "object") {
          if (typeof usage.input_tokens === "number") rawPromptTokens = usage.input_tokens;
          if (typeof usage.input_tokens_details?.cached_tokens === "number") {
            rawCachedTokens = usage.input_tokens_details.cached_tokens;
          }
          if (typeof usage.output_tokens === "number") rawOutputTokens = usage.output_tokens;
          if (typeof usage.output_tokens_details?.reasoning_tokens === "number") {
            rawReasoningTokens = usage.output_tokens_details.reasoning_tokens;
          }
        }
      }
    };

    const finalize = (msg: AssistantMessage | null) => {
      const tEnd = completedMs ?? performance.now();
      const usage = msg?.usage;
      const promptTokens =
        rawPromptTokens ?? ((usage?.input ?? 0) + (usage?.cacheRead ?? 0) + (usage?.cacheWrite ?? 0));
      const cachedTokens = rawCachedTokens ?? (usage?.cacheRead ?? 0);
      const uncachedTokens = Math.max(0, promptTokens - cachedTokens);
      const outputTokens = rawOutputTokens ?? (usage?.output ?? 0);
      if (msg?.stopReason === "aborted" && promptTokens === 0 && outputTokens === 0) {
        return;
      }
      const thinkingTokens = Math.min(outputTokens, rawReasoningTokens ?? (usage?.reasoning ?? 0));
      const visibleOutputTokens = Math.max(0, outputTokens - thinkingTokens);
      const contextTokensUsed = promptTokens + outputTokens;

      const e2eMs = Math.max(tEnd - tStart, 0.001);
      const ttftMs = firstDeltaMs !== null ? Math.max(firstDeltaMs - tStart, 0.001) : e2eMs;
      const decodeMs = firstDeltaMs !== null ? Math.max(tEnd - firstDeltaMs, 0) : 0;

      // Detect server-buffered tool-call-first turns: ds-server buffers each DSML tool call until it
      // closes, so when a turn starts with a tool call (no preceding reasoning/text delta), firstDeltaMs
      // arrives AFTER the 1st tool call finished rather than after the 1st generated token. Treating
      // (tEnd - firstDeltaMs) as decode time would exclude tool call #1's time and artificially inflate TPS.
      const ttftBuffered =
        firstDeltaType === "response.function_call_arguments.delta" ||
        firstDeltaType === "toolcall_delta";

      const decodeS = decodeMs / 1000;
      const ttftS = ttftMs / 1000;
      const e2eS = e2eMs / 1000;

      const validDecode = !ttftBuffered && firstDeltaMs !== null && outputTokens >= 2 && decodeMs >= 15;
      const decodeToks = Math.max(outputTokens - 1, 0);
      const decodeTps = validDecode ? round2(decodeToks / decodeS) : null;
      const itlMs = validDecode ? round2(decodeMs / decodeToks) : null;
      const prefillTps = !ttftBuffered && uncachedTokens > 0 ? round2(uncachedTokens / ttftS) : null;

      // Thinking phase duration & TPS
      const effectiveThinkingEnd = thinkingDoneMs ?? lastThinkingMs;
      const thinkingMs =
        firstThinkingMs !== null && effectiveThinkingEnd !== null
          ? Math.max(effectiveThinkingEnd - firstThinkingMs, 0)
          : 0;
      const validThinking = firstThinkingMs !== null && thinkingTokens >= 2 && thinkingMs >= 15;
      const thinkingTps = validThinking ? round2((thinkingTokens - 1) / (thinkingMs / 1000)) : null;

      // Visible output (non-thinking: text + tool-call) phase duration & TPS:
      // - When a turn had a thinking phase, visible output generation starts right after thinking ended
      //   (`effectiveThinkingEnd -> tEnd`), which accurately measures even server-buffered DSML tool calls!
      // - When there was no thinking phase and the turn wasn't buffered, measure `firstVisibleDeltaMs -> tEnd`
      //   across (visibleOutputTokens - 1) tokens.
      let visibleOutputMs = 0;
      let visibleOutputTps: number | null = null;
      if (effectiveThinkingEnd !== null && visibleOutputTokens > 0) {
        visibleOutputMs = Math.max(tEnd - effectiveThinkingEnd, 0);
        if (visibleOutputTokens >= 2 && visibleOutputMs >= 15) {
          visibleOutputTps = round2(visibleOutputTokens / (visibleOutputMs / 1000));
        }
      } else if (!ttftBuffered && firstVisibleDeltaMs !== null && visibleOutputTokens > 0) {
        visibleOutputMs = Math.max(tEnd - firstVisibleDeltaMs, 0);
        if (visibleOutputTokens >= 2 && visibleOutputMs >= 15) {
          visibleOutputTps = round2((visibleOutputTokens - 1) / (visibleOutputMs / 1000));
        }
      }

      const peakWindowTps = !ttftBuffered ? computePeakWindowTps(allStreamingTimestamps) : null;
      const peakThinkingWindowTps = !ttftBuffered ? computePeakWindowTps(thinkingTimestamps) : null;
      const peakVisibleWindowTps = !ttftBuffered ? computePeakWindowTps(visibleTextTimestamps) : null;

      const toolCalls = (msg?.content ?? [])
        .filter((b): b is Extract<AssistantMessage["content"][number], { type: "toolCall" }> => b.type === "toolCall")
        .map((b) => b.name);

      this.turns.push({
        turn: turnNumber,
        promptTokens,
        cachedTokens,
        uncachedTokens,
        cacheHitPct: promptTokens > 0 ? round2((100 * cachedTokens) / promptTokens) : 0,
        outputTokens,
        thinkingTokens,
        visibleOutputTokens,
        contextTokensUsed,
        ttftMs: round2(ttftMs),
        ttftBuffered,
        firstDeltaType,
        decodeMs: round2(decodeMs),
        thinkingMs: round2(thinkingMs),
        visibleOutputMs: round2(visibleOutputMs),
        e2eMs: round2(e2eMs),
        prefillTps,
        decodeTps,
        thinkingTps,
        visibleOutputTps,
        peakWindowTps,
        peakThinkingWindowTps,
        peakVisibleWindowTps,
        e2eTps: round2(outputTokens / e2eS),
        itlMs,
        streamingDeltas: allStreamingTimestamps.length,
        thinkingDeltas: thinkingTimestamps.length,
        visibleTextDeltas: visibleTextTimestamps.length,
        toolCalls,
        stopReason: msg?.stopReason ?? "unknown",
      });
    };

    const observeStream = (stream: AssistantMessageEventStream) => {
      const origPush = stream.push.bind(stream);
      stream.push = (event) => {
        if (!sawRawProviderEvents) {
          const now = performance.now();
          if (event.type === "thinking_delta") {
            if (firstDeltaMs === null) {
              firstDeltaMs = now;
              firstDeltaType = event.type;
            }
            if (firstThinkingMs === null) firstThinkingMs = now;
            lastThinkingMs = now;
            allStreamingTimestamps.push(now);
            thinkingTimestamps.push(now);
          } else if (event.type === "thinking_end") {
            if (thinkingDoneMs === null) thinkingDoneMs = now;
          } else if (event.type === "text_delta") {
            if (firstDeltaMs === null) {
              firstDeltaMs = now;
              firstDeltaType = event.type;
            }
            if (firstVisibleDeltaMs === null) firstVisibleDeltaMs = now;
            allStreamingTimestamps.push(now);
            visibleTextTimestamps.push(now);
          } else if (event.type === "toolcall_delta") {
            if (firstDeltaMs === null) {
              firstDeltaMs = now;
              firstDeltaType = event.type;
            }
            if (firstVisibleDeltaMs === null) firstVisibleDeltaMs = now;
            toolArgDeltas += 1;
          }
        }
        if (event.type === "done") {
          finalize(event.message);
        } else if (event.type === "error") {
          finalize(event.error);
        }
        return origPush(event);
      };
    };

    return { turnNumber, onProviderEvent, observeStream };
  }

  recordToolExec(toolName: string, durationMs: number, isError: boolean): void {
    this.toolExecs.push({
      turn: this.turnSeq,
      toolName,
      durationMs: round2(durationMs),
      isError,
    });
  }

  summarize(
    wallSeconds: number,
    serverMetricsDelta: ServerMetricsDelta | null,
    modelContextWindow = 1_048_576,
  ): BenchmarkSummary {
    const turns = this.turns;
    const bufferedTurns = turns.filter((t) => t.ttftBuffered).length;
    const totalPromptTokens = turns.reduce((s, t) => s + t.promptTokens, 0);
    const totalCachedTokens = turns.reduce((s, t) => s + t.cachedTokens, 0);
    const totalUncachedPromptTokens = turns.reduce((s, t) => s + t.uncachedTokens, 0);
    const totalGeneratedTokens = turns.reduce((s, t) => s + t.outputTokens, 0);
    const totalThinkingTokens = turns.reduce((s, t) => s + t.thinkingTokens, 0);
    const totalVisibleOutputTokens = turns.reduce((s, t) => s + t.visibleOutputTokens, 0);

    const maxContextTokensUsed = turns.length > 0 ? Math.max(...turns.map((t) => t.contextTokensUsed)) : 0;
    const maxPromptTokens = turns.length > 0 ? Math.max(...turns.map((t) => t.promptTokens)) : 0;
    const finalContextTokens = turns.length > 0 ? turns[turns.length - 1]!.contextTokensUsed : 0;
    const maxContextUtilizationPct =
      modelContextWindow > 0 ? round2((100 * maxContextTokensUsed) / modelContextWindow) : 0;

    const llmSeconds = turns.reduce((s, t) => s + t.e2eMs / 1000, 0);
    const toolExecSeconds = this.toolExecs.reduce((s, x) => s + x.durationMs / 1000, 0);

    const unbufferedTurns = turns.filter((t) => !t.ttftBuffered);
    const prefillSeconds = unbufferedTurns.reduce((s, t) => s + t.ttftMs / 1000, 0);

    // Total decode TPS (thinking + visible output)
    const validDecodeTurns = turns.filter((t) => t.decodeTps !== null && t.outputTokens >= 2);
    const decodeSeconds = validDecodeTurns.reduce((s, t) => s + t.decodeMs / 1000, 0);
    const validDecodeTokens = validDecodeTurns.reduce((s, t) => s + Math.max(t.outputTokens - 1, 0), 0);

    const accurateDecodeTps =
      decodeSeconds > 0 && validDecodeTokens > 0 ? round2(validDecodeTokens / decodeSeconds) : null;
    const itlMeanMs =
      validDecodeTokens > 0 && decodeSeconds > 0 ? round2((decodeSeconds * 1000) / validDecodeTokens) : null;

    const itlsSorted = validDecodeTurns
      .map((t) => t.itlMs!)
      .filter((x) => Number.isFinite(x))
      .sort((a, b) => a - b);

    // Thinking-only TPS
    const validThinkingTurns = turns.filter((t) => t.thinkingTps !== null && t.thinkingTokens >= 2);
    const thinkingSeconds = validThinkingTurns.reduce((s, t) => s + t.thinkingMs / 1000, 0);
    const validThinkingTokens = validThinkingTurns.reduce((s, t) => s + Math.max(t.thinkingTokens - 1, 0), 0);
    const accurateThinkingTps =
      thinkingSeconds > 0 && validThinkingTokens > 0 ? round2(validThinkingTokens / thinkingSeconds) : null;

    const substantialThinking = validThinkingTurns.filter((t) => t.thinkingTokens >= 16);
    const maxThinkingCandidates = substantialThinking.length > 0 ? substantialThinking : validThinkingTurns;
    const maxTurnThinkingTps =
      maxThinkingCandidates.length > 0 ? Math.max(...maxThinkingCandidates.map((t) => t.thinkingTps!)) : null;

    // Visible output-only (non-thinking) TPS
    const validVisibleTurns = turns.filter((t) => t.visibleOutputTps !== null && t.visibleOutputTokens >= 2);
    const visibleOutputSeconds = validVisibleTurns.reduce((s, t) => s + t.visibleOutputMs / 1000, 0);
    const validVisibleTokens = validVisibleTurns.reduce(
      (s, t) => s + (t.thinkingTokens > 0 ? t.visibleOutputTokens : Math.max(t.visibleOutputTokens - 1, 0)),
      0,
    );
    const accurateVisibleOutputTps =
      visibleOutputSeconds > 0 && validVisibleTokens > 0
        ? round2(validVisibleTokens / visibleOutputSeconds)
        : null;

    const substantialVisible = validVisibleTurns.filter((t) => t.visibleOutputTokens >= 16);
    const maxVisibleCandidates = substantialVisible.length > 0 ? substantialVisible : validVisibleTurns;
    const maxTurnVisibleOutputTps =
      maxVisibleCandidates.length > 0 ? Math.max(...maxVisibleCandidates.map((t) => t.visibleOutputTps!)) : null;

    const effectiveVisibleOutputDecodeTps =
      decodeSeconds > 0 ? round2(totalVisibleOutputTokens / decodeSeconds) : null;
    const effectiveVisibleOutputLlmTps = llmSeconds > 0 ? round2(totalVisibleOutputTokens / llmSeconds) : 0;

    // Sustained max turn decode TPS (prefer turns with >= 16 output tokens)
    const substantialTurns = validDecodeTurns.filter((t) => t.outputTokens >= 16);
    const maxCandidates = substantialTurns.length > 0 ? substantialTurns : validDecodeTurns;
    const maxTurnDecodeTps =
      maxCandidates.length > 0 ? Math.max(...maxCandidates.map((t) => t.decodeTps!)) : null;

    const maxOrNull = (vals: Array<number | null>): number | null => {
      const nums = vals.filter((x): x is number => x !== null);
      return nums.length > 0 ? Math.max(...nums) : null;
    };

    const peakWindowDecodeTps = maxOrNull(turns.map((t) => t.peakWindowTps));
    const peakThinkingWindowTps = maxOrNull(turns.map((t) => t.peakThinkingWindowTps));
    const peakVisibleWindowTps = maxOrNull(turns.map((t) => t.peakVisibleWindowTps));

    const turn1 = turns[0];
    const warm = turns.slice(1);
    const warmUnbuffered = warm.filter((t) => !t.ttftBuffered);
    const warmTtfts = warmUnbuffered.map((t) => t.ttftMs).sort((a, b) => a - b);
    const warmPrompt = warm.reduce((s, t) => s + t.promptTokens, 0);
    const warmCached = warm.reduce((s, t) => s + t.cachedTokens, 0);

    const toolCallsByName: Record<string, number> = {};
    let toolErrors = 0;
    for (const ex of this.toolExecs) {
      toolCallsByName[ex.toolName] = (toolCallsByName[ex.toolName] ?? 0) + 1;
      if (ex.isError) toolErrors += 1;
    }

    return {
      turns: turns.length,
      bufferedTurns,
      wallSeconds: round2(wallSeconds),
      llmSeconds: round2(llmSeconds),
      prefillSeconds: round2(prefillSeconds),
      decodeSeconds: round2(decodeSeconds),
      thinkingSeconds: round2(thinkingSeconds),
      visibleOutputSeconds: round2(visibleOutputSeconds),
      toolExecSeconds: round2(toolExecSeconds),
      modelContextWindow,
      maxContextTokensUsed,
      maxPromptTokens,
      finalContextTokens,
      maxContextUtilizationPct,
      coldPrefillTokens: turn1?.promptTokens ?? 0,
      coldPrefillCachedTokens: turn1?.cachedTokens ?? 0,
      coldPrefillUncachedTokens: turn1?.uncachedTokens ?? 0,
      coldTtftMs: turn1 && !turn1.ttftBuffered ? turn1.ttftMs : null,
      coldPrefillTps: turn1?.prefillTps ?? null,
      warmTurns: warm.length,
      warmTtftMeanMs:
        warmTtfts.length > 0 ? round2(warmTtfts.reduce((a, b) => a + b, 0) / warmTtfts.length) : null,
      warmTtftP50Ms: percentile(warmTtfts, 50),
      warmTtftMaxMs: warmTtfts.length > 0 ? warmTtfts[warmTtfts.length - 1]! : null,
      totalPromptTokens,
      totalCachedTokens,
      totalUncachedPromptTokens,
      overallCacheHitPct: totalPromptTokens > 0 ? round2((100 * totalCachedTokens) / totalPromptTokens) : 0,
      warmCacheHitPct: warmPrompt > 0 ? round2((100 * warmCached) / warmPrompt) : 0,
      totalGeneratedTokens,
      totalThinkingTokens,
      totalVisibleOutputTokens,
      thinkingTokenSharePct:
        totalGeneratedTokens > 0 ? round2((100 * totalThinkingTokens) / totalGeneratedTokens) : 0,
      accurateDecodeTps,
      maxTurnDecodeTps,
      peakWindowDecodeTps,
      accurateThinkingTps,
      maxTurnThinkingTps,
      peakThinkingWindowTps,
      accurateVisibleOutputTps,
      maxTurnVisibleOutputTps,
      peakVisibleWindowTps,
      effectiveVisibleOutputDecodeTps,
      effectiveVisibleOutputLlmTps,
      llmE2eTps: llmSeconds > 0 ? round2(totalGeneratedTokens / llmSeconds) : 0,
      wallE2eTps: wallSeconds > 0 ? round2(totalGeneratedTokens / wallSeconds) : 0,
      itlMeanMs,
      itlP50Ms: percentile(itlsSorted, 50),
      itlP95Ms: percentile(itlsSorted, 95),
      toolCallsTotal: this.toolExecs.length,
      toolCallsByName,
      toolErrors,
      serverMetricsDelta,
    };
  }
}
