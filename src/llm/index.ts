import type { Context } from '@deepseek-ai/cordis'
import z from '@deepseek-ai/schemastery'
import * as dshLlm from '@deepseek-ai/dsh-llm'
import { resolveRetryPolicy, type RetryPolicyConfig } from '@deepseek-ai/dsh-llm'
import { AdpAdapter, resolveGatewayApiKey, type AttachmentProviderLike } from './adapter.ts'
import { BUILTIN_MODELS, DEFAULT_MODEL_ID } from '../core/models.ts'
import { unwrapVolatile, volatileField } from '../core/service.ts'

const resolveImageAttachmentAccessFn = (dshLlm as {
  resolveImageAttachmentAccess?: (
    attachments: unknown,
    mapHostPath: (hostPath: string) => string | undefined,
    ref: unknown,
  ) => { readonlyPath: string } | undefined
}).resolveImageAttachmentAccess

export const name = 'llm-adp'
export const inject = ['llm', 'adp']

export interface ModelConfig {
  id: string
  name?: string
  contextWindow?: number
  inputModalities?: ('text' | 'image')[]
}

export interface Config {
  models?: ModelConfig[]
  providers?: string[]
  defaultModel?: string
  apiKeyEnv?: string
  retryPolicy?: RetryPolicyConfig
  streamIdleTimeoutMs?: number
}

export const Config: z<Config> = z.object({
  models: volatileField(z.array(z.object({
    id: z.string().pattern(/^\S+$/).required(),
    name: z.string().pattern(/\S/),
    contextWindow: z.natural().min(1),
    inputModalities: z.union([z.const(undefined), z.array(z.union(['text', 'image'])).min(1)]),
  })).default([])),
  providers: z.array(z.string()).default(['adp']),
  defaultModel: volatileField(z.string().default(DEFAULT_MODEL_ID)),
  apiKeyEnv: volatileField(z.string().role('credential-ref')),
  streamIdleTimeoutMs: volatileField(z.number().min(1).default(300_000)),
})

export function apply(ctx: Context, config: Config): void {
  const providers = config.providers?.length ? config.providers : ['adp']
  const adapter = new AdpAdapter({
    adp: () => ctx.adp,
    models: async () => {
      const catalog = await ctx.adp.listModels().catch(() => [...BUILTIN_MODELS])
      const models = new Map((catalog.length ? catalog : BUILTIN_MODELS).map((model) => [model.id, { ...model }]))
      for (const model of unwrapVolatile(config.models) ?? []) {
        const existing = models.get(model.id)
        models.set(model.id, {
          id: model.id,
          name: model.name ?? existing?.name ?? model.id,
          contextWindow: model.contextWindow ?? existing?.contextWindow,
          inputModalities: model.inputModalities ?? existing?.inputModalities,
        })
      }
      return [...models.values()]
    },
    resolveApiKey: () => resolveGatewayApiKey(ctx.adp, 'llm-adp'),
    retryPolicy: resolveRetryPolicy(config.retryPolicy, 'llm-adp: retryPolicy'),
    get streamIdleTimeoutMs() {
      return unwrapVolatile(config.streamIdleTimeoutMs) ?? 300_000
    },
    resolveAttachments: () => ctx.get('attachments') as AttachmentProviderLike | undefined,
    resolveImageAccess: (attachments, ref) => {
      const fsService = ctx.get('fs') as { processPathFromHostPath?: (p: string) => string | undefined } | undefined
      if (typeof resolveImageAttachmentAccessFn === 'function') {
        return resolveImageAttachmentAccessFn(
          attachments,
          (hostPath) => fsService?.processPathFromHostPath ? fsService.processPathFromHostPath(hostPath) : hostPath,
          ref,
        )
      }
      const hostPath = attachments.imageHostPath?.(ref)
      if (!hostPath) return undefined
      const readonlyPath = fsService?.processPathFromHostPath ? fsService.processPathFromHostPath(hostPath) : hostPath
      return readonlyPath ? { readonlyPath } : undefined
    },
  })
  ctx.llm.registerAdapter(providers, adapter)
  try {
    ctx.llm.registerConfigurableProviders(providers.map((provider) => ({
      provider,
      displayName: 'Tencent Cloud ADP',
      settingsNs: 'llm-adp',
      settingsPath: [],
    })))
  } catch (error) {
    // Optional when the surrounding deployment serves no settings page; log it
    // because a silent failure here is exactly why the provider would go missing
    // from the Models page.
    ctx.logger?.warn?.(`llm-adp: could not register configurable providers: ${String(error)}`)
  }
}
