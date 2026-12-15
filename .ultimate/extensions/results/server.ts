import type { JsonValue } from '@earendil-works/chord/json'
import { defineExtension } from '@earendil-works/pi-durable'
import { readReceiptDetail, readResultsSummary } from './reader.ts'

type ResultsCtx = { host: { projectRoot: string } }

export default defineExtension({ name: 'results' })

export const pollActions = ['summary']

export const actions = {
  async summary(_args: JsonValue, ctx: ResultsCtx) {
    return readResultsSummary(ctx.host.projectRoot)
  },
  async detail(file: JsonValue, ctx: ResultsCtx) {
    return readReceiptDetail(ctx.host.projectRoot, file)
  },
}
