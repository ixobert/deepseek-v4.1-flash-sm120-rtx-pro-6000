import { ChevronRightIcon, TriangleAlertIcon } from '@lucide/solid'
import { For, Show } from 'solid-js'
import {
  Collapsible,
  CollapsibleContent,
  CollapsibleTrigger,
} from '@/components/ui/collapsible.solid.tsx'
import {
  actionRef,
  cn,
  formatAgo,
  formatDuration,
  useAction,
  useExtensionUiState,
} from '@/sdk/solid'
import type {
  ConcurrencyPoint,
  ReceiptDetail,
  ReceiptKind,
  ReceiptStatus,
  ReceiptSummary,
} from './types.shared.ts'

export const DetailAction = actionRef<string, ReceiptDetail>('results', 'detail')

export const KIND_LABEL: Record<ReceiptKind, string> = {
  full_model: 'Full model',
  baseline: 'Historical baseline',
  probe: 'SM103 Probe',
  agent_eval: 'Agent eval',
  verification: 'Verification',
  failed: 'Failed',
  malformed: 'Malformed',
  unknown: 'Unknown',
}

export const statusTone = (s: ReceiptStatus) =>
  s === 'pass'
    ? 'text-success bg-success/10 border-success/30'
    : s === 'timeout' || s === 'partial'
      ? 'text-warning bg-warning/10 border-warning/30'
      : 'text-error bg-error/10 border-error/30'

export const fmtNum = (v: number | null, digits = 1) => (v === null ? '—' : v.toFixed(digits))
export const pointAt = (sweep: ConcurrencyPoint[], c: number) => sweep.find((p) => p.concurrency === c)

const KIND_NOTICE: Partial<Record<ReceiptKind, string>> = {
  baseline: 'Historical reported baseline — not newly validated for correctness, quality, or full context.',
  probe: 'SM103 kernel / layer-0 probe — not real full-model end-to-end throughput.',
  verification: 'Setup / path verification only — inference throughput was not measured.',
}

function noticeFor(r: ReceiptSummary): string | null {
  if (r.label.startsWith('Mock cycle')) return 'Mock engine cycle — not real full-model inference.'
  return KIND_NOTICE[r.kind] ?? null
}

export function ReceiptInspector(props: { file: string; receipt: ReceiptSummary | undefined }) {
  const detail = useAction(DetailAction, () => props.file)
  const rawOpen = useExtensionUiState('rawJsonOpen', false)
  const r = () => props.receipt
  const notice = () => (r() ? noticeFor(r()!) : null)

  return (
    <section class="space-y-3 border-t border-border/70 pt-4">
      <div class="flex flex-wrap items-start justify-between gap-2">
        <div class="min-w-0">
          <h2 class="truncate text-[14px] font-medium text-foreground">{r()?.label ?? props.file}</h2>
          <p class="mt-0.5 font-mono text-[11px] text-muted-foreground">
            {props.file}
            <Show when={r()?.timestampMs}>{(ms) => ` · ${formatAgo(ms(), undefined, { ago: true })}`}</Show>
            {r()?.elapsedSeconds != null ? ` · ${formatDuration(r()!.elapsedSeconds! * 1000)}` : ''}
            {r()?.gb300FreeGib != null
              ? ` · HBM ${r()!.gb300FreeGib!.toFixed(1)}${r()!.gb300TotalGib != null ? `/${r()!.gb300TotalGib!.toFixed(1)}` : ''} GiB free`
              : ''}
          </p>
        </div>
        <Show when={r()}>
          {(item) => (
            <div class="flex items-center gap-1.5 font-mono text-[11px]">
              <span class="rounded border border-border/70 bg-muted px-1.5 py-0.5 text-muted-foreground">
                {KIND_LABEL[item().kind]}
              </span>
              <span class={cn('rounded border px-1.5 py-0.5', statusTone(item().status))}>
                {item().status}
              </span>
            </div>
          )}
        </Show>
      </div>

      <Show when={notice()}>
        {(text) => (
          <p class="rounded-md border border-warning/30 bg-warning/10 px-3 py-2 text-[12px] text-warning">
            {text()}
          </p>
        )}
      </Show>

      <Show when={r()?.parseError}>
        {(err) => (
          <div class="flex items-start gap-2 rounded-md border border-error/30 bg-error/10 px-3 py-2 text-[12px] text-error">
            <TriangleAlertIcon class="mt-0.5 size-3.5 shrink-0" />
            <span class="font-mono break-all">Malformed JSON: {err()}</span>
          </div>
        )}
      </Show>

      <Show when={(r()?.blockers.length ?? 0) > 0}>
        <div class="rounded-md border border-error/30 bg-error/10 px-3 py-2 text-[12px] text-error">
          <div class="font-medium">Blockers / caveats</div>
          <ul class="mt-1 list-disc space-y-0.5 pl-4 font-mono text-[11px]">
            <For each={r()?.blockers} keyed={false}>{(b) => <li>{b()}</li>}</For>
          </ul>
        </div>
      </Show>

      <Show when={r()}>
        {(item) => (
          <div class="grid gap-2 sm:grid-cols-3">
            <div class="rounded-md border border-border/70 bg-card px-3 py-2">
              <div class="text-[11px] text-muted-foreground">Quality</div>
              <div class="mt-0.5 text-[12px] text-foreground">{item().qualitySummary}</div>
            </div>
            <div class="rounded-md border border-border/70 bg-card px-3 py-2">
              <div class="text-[11px] text-muted-foreground">Coherence</div>
              <div class="mt-0.5 font-mono text-[12px] text-foreground">{item().coherence}</div>
            </div>
            <div class="rounded-md border border-border/70 bg-card px-3 py-2">
              <div class="text-[11px] text-muted-foreground">Context / KV</div>
              <div class="mt-0.5 font-mono text-[12px] text-foreground">{item().contextKvValidation}</div>
            </div>
          </div>
        )}
      </Show>

      <Show when={(r()?.realModelSweep.length ?? 0) > 0}>
        <div class="overflow-x-auto rounded-md border border-border/70">
          <table class="w-full border-collapse text-left font-mono text-[11px]">
            <thead class="bg-muted/60 text-muted-foreground">
              <tr>
                <th class="px-2.5 py-1.5 font-medium">C</th>
                <th class="px-2.5 py-1.5 font-medium">Agg TPS</th>
                <th class="px-2.5 py-1.5 font-medium">Per-stream</th>
                <th class="px-2.5 py-1.5 font-medium">Decode</th>
                <th class="px-2.5 py-1.5 font-medium">TTFT ms</th>
                <th class="px-2.5 py-1.5 font-medium">ITL ms</th>
              </tr>
            </thead>
            <tbody class="divide-y divide-border/60">
              <For each={r()?.realModelSweep} keyed={(p) => p.concurrency}>
                {(p) => (
                  <tr>
                    <td class="px-2.5 py-1.5 text-foreground">
                      C={p().concurrency}
                      {p().requestsOk !== null && p().requestsOk! < p().concurrency
                        ? ` (${p().requestsOk}/${p().concurrency} ok)`
                        : ''}
                    </td>
                    <td class="px-2.5 py-1.5 text-foreground">{fmtNum(p().aggregateE2eTps)}</td>
                    <td class="px-2.5 py-1.5">{fmtNum(p().perStreamE2eTps)}</td>
                    <td class="px-2.5 py-1.5">{fmtNum(p().meanDecodeTps)}</td>
                    <td class="px-2.5 py-1.5 text-muted-foreground">{fmtNum(p().meanTtftMs, 0)}</td>
                    <td class="px-2.5 py-1.5 text-muted-foreground">{fmtNum(p().meanItlMs, 2)}</td>
                  </tr>
                )}
              </For>
            </tbody>
          </table>
        </div>
      </Show>

      <Show when={(r()?.probeLayer0.length ?? 0) > 0}>
        <div class="space-y-1">
          <div class="text-[11px] text-muted-foreground">Layer-0 probe projection (not full-model TPS)</div>
          <div class="overflow-x-auto rounded-md border border-border/70">
            <table class="w-full border-collapse text-left font-mono text-[11px]">
              <thead class="bg-muted/60 text-muted-foreground">
                <tr>
                  <th class="px-2.5 py-1.5 font-medium">Batch</th>
                  <th class="px-2.5 py-1.5 font-medium">Proj. per-stream</th>
                  <th class="px-2.5 py-1.5 font-medium">Proj. aggregate</th>
                </tr>
              </thead>
              <tbody class="divide-y divide-border/60">
                <For each={r()?.probeLayer0} keyed={(p) => p.batchSize}>
                  {(p) => (
                    <tr>
                      <td class="px-2.5 py-1.5">B={p().batchSize}</td>
                      <td class="px-2.5 py-1.5">{fmtNum(p().projectedPerStreamTps)}</td>
                      <td class="px-2.5 py-1.5">{fmtNum(p().projectedAggregateTps)}</td>
                    </tr>
                  )}
                </For>
              </tbody>
            </table>
          </div>
        </div>
      </Show>

      <Show when={(r()?.kernels.length ?? 0) > 0}>
        <div class="overflow-x-auto rounded-md border border-border/70">
          <table class="w-full border-collapse text-left font-mono text-[11px]">
            <thead class="bg-muted/60 text-muted-foreground">
              <tr>
                <th class="px-2.5 py-1.5 font-medium">Kernel</th>
                <th class="px-2.5 py-1.5 font-medium">Tier</th>
                <th class="px-2.5 py-1.5 font-medium">Avg µs</th>
                <th class="px-2.5 py-1.5 font-medium">GB/s</th>
              </tr>
            </thead>
            <tbody class="divide-y divide-border/60">
              <For each={r()?.kernels} keyed={false}>
                {(k) => (
                  <tr>
                    <td class="px-2.5 py-1.5 text-foreground">{k().name}</td>
                    <td class="px-2.5 py-1.5 text-muted-foreground">{k().tier}</td>
                    <td class="px-2.5 py-1.5">{fmtNum(k().avgUs)}</td>
                    <td class="px-2.5 py-1.5">{fmtNum(k().effectiveGbS)}</td>
                  </tr>
                )}
              </For>
            </tbody>
          </table>
        </div>
      </Show>

      <Collapsible bind={rawOpen}>
        <CollapsibleTrigger
          aria-label={`Toggle raw JSON for ${props.file}`}
          class="flex items-center gap-1.5 font-mono text-[12px] text-muted-foreground hover:text-foreground"
        >
          <ChevronRightIcon class={cn('size-3.5 transition-transform', rawOpen[0]() && 'rotate-90')} />
          <span>Raw JSON</span>
          <Show when={detail.data()?.truncated}><span class="text-warning">(truncated at 256 KiB)</span></Show>
        </CollapsibleTrigger>
        <CollapsibleContent class="mt-2">
          <Show when={detail.loading() && !detail.data()}>
            <p class="font-mono text-[11px] text-muted-foreground">Loading raw JSON…</p>
          </Show>
          <Show when={detail.error()}>
            {(err) => <p class="font-mono text-[11px] text-error">Failed to load: {String(err())}</p>}
          </Show>
          <Show when={detail.data()}>
            {(d) => (
              <pre class="max-h-96 overflow-auto rounded-md border border-border/70 bg-terminal p-3 font-mono text-[11px] leading-relaxed text-foreground/90">
                {d().raw}
              </pre>
            )}
          </Show>
        </CollapsibleContent>
      </Collapsible>
    </section>
  )
}
