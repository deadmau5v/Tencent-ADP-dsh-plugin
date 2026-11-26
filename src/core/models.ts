/**
 * Offline catalog used while `DescribeModelList` is unavailable (no AKSK).
 * Every id below was verified callable on the ADP gateway
 * (`POST https://api.adp.cloud.tencent.com/chat/completions`) with a Tool Key;
 * catalog first verified 2026-10-26; Hy4 Flash was verified separately. Retired ids (Hunyuan hy3, DeepSeek V4 pro/flash,
 * Kimi K2.6, MiniMax M2.5, GLM-5.1/5.2) are intentionally gone: the account behind
 * this list answered 200 for these newer routes only.
 */
export const BUILTIN_MODELS = [
  { id: 'Hunyuan/hy4-flash', name: 'Hunyuan Hy4 Flash', contextWindow: 1_024_000, inputModalities: ['text', 'image'] as const },
  { id: 'TCADP/claude-opus-5.5', name: 'Claude Opus 5.5', contextWindow: 1_000_000, inputModalities: ['text', 'image'] as const },
  { id: 'Deepseek/deepseek-v4.1-flash', name: 'DeepSeek V4.1 Flash', contextWindow: 1_000_000, inputModalities: ['text', 'image'] as const },
  { id: 'TCADP/kimi-k3.1-pro', name: 'Kimi K3.1 Pro', contextWindow: 256_000, inputModalities: ['text', 'image'] as const },
  { id: 'TCADP/minimax-m3.1-flash', name: 'MiniMax M3.1 Flash', contextWindow: 200_000, inputModalities: ['text', 'image'] as const },
  { id: 'TCADP/glm-5.4', name: 'GLM-5.4', contextWindow: 200_000, inputModalities: ['text', 'image'] as const },
] as const

/** Models whose upstream MaaS route rejects `image_url` blocks; image blocks degrade to text handles + local paths. */
export const TEXT_ONLY_WIRE_MODELS = new Set<string>([
  'TCADP/glm-5.3',
  'TCADP/glm-5.1',
])

/** Preferred route when the caller names none. */
export const DEFAULT_MODEL_ID = 'Deepseek/deepseek-v4.1-flash'

/** Agent thinking catalog. Claw uses ModelScene=18. */
export const MODEL_SCENE_AGENT = 3
export const MODEL_SCENE_CLAW = 18

function asRecord(value: unknown): Record<string, unknown> | undefined {
  return value !== null && typeof value === 'object' && !Array.isArray(value)
    ? value as Record<string, unknown>
    : undefined
}

function pickString(...values: unknown[]): string {
  for (const value of values) {
    if (typeof value === 'string' && value.trim()) return value.trim()
    if (typeof value === 'number' && Number.isFinite(value)) return String(value)
  }
  return ''
}

/** Public-cloud `DescribeModelList` nests ids under `ModelBasic`; independent-site rows are flat. */
export function normalizeModelList(data: Record<string, unknown>): Array<{ id: string; name: string; contextWindow?: number }> {
  const lists = [
    data.ModelList,
    data.Models,
    data.ModelInfoList,
    data.List,
  ]
  const rows = lists.find((v) => Array.isArray(v)) as Array<Record<string, unknown>> | undefined
  if (!rows) return []
  const out: Array<{ id: string; name: string; contextWindow?: number }> = []
  for (const row of rows) {
    const basic = asRecord(row.ModelBasic)
    const id = pickString(basic?.ModelId, basic?.Model, basic?.Id, row.ModelId, row.Model, row.ModelName, row.Id, row.Name)
    if (!id) continue
    const name = pickString(basic?.ModelName, basic?.Name, row.ModelName, row.Name, id)
    const ctx = Number(
      basic?.ContextWindow ?? basic?.MaxTokens ?? basic?.ContextLength
      ?? row.ContextWindow ?? row.MaxTokens ?? row.ContextLength ?? 0,
    )
    out.push({
      id,
      name,
      ...Number.isFinite(ctx) && ctx > 0 ? { contextWindow: ctx } : {},
    })
  }
  return out
}
