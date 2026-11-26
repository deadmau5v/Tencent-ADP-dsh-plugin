import {
  LlmAdapter,
  LlmError,
  assertUsableApiKey,
  attributionHeaders,
  resolveRetryPolicy,
} from '@deepseek-ai/dsh-llm'
import type {
  GenerateOptions,
  LlmModelInfo,
  LlmProviderInfo,
  LlmResolvedModelInfo,
  ResolvedRetryPolicy,
  StreamChunk,
} from '@deepseek-ai/dsh-llm'
import { idleWatchdog, timeoutOf } from '@deepseek-ai/dsh-timeout'
import { GATEWAY_CHAT_PATH } from '../core/hosts.ts'
import { AdpError, INVALID_CREDENTIAL, MISSING_CREDENTIAL } from '../core/errors.ts'
import { BUILTIN_MODELS } from '../core/models.ts'
import type { AdpService } from '../core/service.ts'
import {
  httpErrorCode,
  serializeRequest,
  type ImageSerializationContext,
  type PreparedImageVersion,
} from './serialize.ts'
import { parseSse, translate } from './sse.ts'

const STREAM_IDLE = 'LLM_STREAM_IDLE_TIMEOUT'
const DEFAULT_IDLE_MS = 300_000
const DEFAULT_CONTEXT = 256_000
const DEFAULT_IMAGE_MAX_BYTES = 1_048_576

export interface AttachmentProviderLike {
  readImageRequest(
    ref: Record<string, unknown>,
    target: { width: number; height: number; maxBytes: number },
    signal?: AbortSignal,
  ): Promise<PreparedImageVersion>
  imageHostPath?(ref: Record<string, unknown>): string | undefined
}

export interface AdpAdapterHooks {
  adp: () => AdpService
  models: () => Promise<Array<{ id: string; name: string; contextWindow?: number; inputModalities?: readonly ('text' | 'image')[] }>>
  resolveApiKey: () => Promise<string>
  retryPolicy: ResolvedRetryPolicy
  streamIdleTimeoutMs: number
  resolveAttachments?: () => AttachmentProviderLike | undefined
  resolveImageAccess?: (
    attachments: AttachmentProviderLike,
    ref: Record<string, unknown>,
  ) => { readonlyPath: string } | undefined
}

function collectImageRefs(options: GenerateOptions): Map<string, Record<string, unknown>> {
  const refs = new Map<string, Record<string, unknown>>()
  for (const message of options.messages) {
    for (const block of message.content) {
      const b = block as { type: string; attachment?: Record<string, unknown>; offloaded?: boolean }
      if (b.type === 'image' && b.attachment && b.offloaded !== true) {
        const id = String(b.attachment.attachmentId ?? '')
        if (id) refs.set(id, b.attachment)
      }
      if (b.type === 'tool-result') {
        const inner = (block as { content?: unknown[] }).content ?? []
        for (const sub of inner) {
          const sb = sub as { type: string; attachment?: Record<string, unknown>; offloaded?: boolean }
          if (sb.type === 'image' && sb.attachment && sb.offloaded !== true) {
            const id = String(sb.attachment.attachmentId ?? '')
            if (id) refs.set(id, sb.attachment)
          }
        }
      }
    }
  }
  return refs
}

async function prepareImages(
  options: GenerateOptions,
  hooks: AdpAdapterHooks,
  signal: AbortSignal,
): Promise<ImageSerializationContext | undefined> {
  const refs = collectImageRefs(options)
  const attachments = hooks.resolveAttachments?.()
  const versions = new Map<string, PreparedImageVersion>()
  if (refs.size > 0 && attachments) {
    const entries = [...refs.entries()]
    const loaded = await Promise.all(
      entries.map(([, ref]) =>
        attachments.readImageRequest(
          ref,
          {
            width: Number(ref.width ?? 1024),
            height: Number(ref.height ?? 1024),
            maxBytes: Number(ref.bytes ?? DEFAULT_IMAGE_MAX_BYTES),
          },
          signal,
        )),
    )
    for (let i = 0; i < entries.length; i++) {
      versions.set(entries[i]![0], loaded[i]!)
    }
  }
  if (refs.size === 0 && !attachments) return undefined
  return {
    versions,
    resolveImageAccess: (ref) =>
      attachments && hooks.resolveImageAccess
        ? hooks.resolveImageAccess(attachments, ref)
        : undefined,
  }
}

export class AdpAdapter extends LlmAdapter {
  constructor(private readonly hooks: AdpAdapterHooks) {
    super()
  }

  override providerInfo(provider: string): LlmProviderInfo {
    return { id: provider, name: 'Tencent Cloud ADP' }
  }

  override providerRetryPolicy(): ResolvedRetryPolicy {
    return this.hooks.retryPolicy
  }

  override async listModels(provider: string): Promise<readonly LlmModelInfo[]> {
    const models = await this.hooks.models()
    const list = models.length > 0 ? models : BUILTIN_MODELS
    return list.map((model) => ({
      provider,
      id: model.id,
      name: model.name,
      inputModalities: [...(model.inputModalities ?? ['text', 'image'])] as ('text' | 'image')[],
    }))
  }

  override async resolveModel(provider: string, model: string): Promise<LlmResolvedModelInfo> {
    const models = await this.hooks.models().catch(() => [...BUILTIN_MODELS])
    const configured = models.find((m) => m.id === model)
    return {
      provider,
      id: model,
      name: configured?.name ?? model,
      inputModalities: [...(configured?.inputModalities ?? ['text', 'image'])] as ('text' | 'image')[],
      context: { contextWindow: configured?.contextWindow ?? DEFAULT_CONTEXT },
    }
  }

  async * stream(options: GenerateOptions): AsyncIterable<StreamChunk> {
    const apiKey = await this.hooks.resolveApiKey()
    const adp = this.hooks.adp()
    const consumer = new AbortController()
    const upstream = options.signal === undefined
      ? consumer.signal
      : AbortSignal.any([options.signal, consumer.signal])
    using watchdog = idleWatchdog(upstream, this.hooks.streamIdleTimeoutMs, STREAM_IDLE)
    const iterator = this.request(options, watchdog.signal, adp, apiKey, () => watchdog.pulse())[Symbol.asyncIterator]()
    let exhausted = false
    try {
      while (true) {
        const result = await watchdog.next(iterator)
        if (result.done) {
          exhausted = true
          return
        }
        yield result.value
      }
    } catch (error: unknown) {
      if (timeoutOf(watchdog.signal, STREAM_IDLE) !== undefined) {
        throw new LlmError(`ADP stream idle timeout after ${this.hooks.streamIdleTimeoutMs}ms`, 'TIMEOUT', { cause: error })
      }
      if (options.signal?.aborted) {
        throw new LlmError('ADP request aborted by caller', 'ABORTED', { cause: error })
      }
      if (error instanceof LlmError) throw error
      throw new LlmError(`ADP API stream from ${adp.gatewayBaseURL()} failed`, 'TRANSPORT', { cause: error })
    } finally {
      consumer.abort('ADP stream consumer stopped')
      if (!exhausted && iterator.return) {
        try { await iterator.return() } catch { /* teardown */ }
      }
    }
  }

  private async * request(
    options: GenerateOptions,
    signal: AbortSignal,
    adp: AdpService,
    apiKey: string,
    onComment: () => void,
  ): AsyncIterable<StreamChunk> {
    const imageContext = await prepareImages(options, this.hooks, signal)
    const payload = JSON.stringify(serializeRequest(options, imageContext))
    const headers = {
      authorization: `Bearer ${apiKey}`,
      'content-type': 'application/json',
      accept: 'text/event-stream',
      ...attributionHeaders(),
    }
    let response: Response
    try {
      response = await fetch(`${adp.gatewayBaseURL()}${GATEWAY_CHAT_PATH}`, {
        method: 'POST',
        headers,
        body: payload,
        signal,
      })
    } catch (error: unknown) {
      if (signal.aborted) throw error
      throw new LlmError(`ADP API request to ${adp.gatewayBaseURL()} failed`, 'TRANSPORT', { cause: error })
    }
    if (!response.ok) {
      let message = `ADP API error (HTTP ${response.status})`
      try {
        const parsed = await response.json() as { error?: { message?: string } }
        if (parsed.error?.message) message = parsed.error.message.replace(apiKey, '***')
      } catch { /* status is enough */ }
      throw new LlmError(message, httpErrorCode(response.status), { status: response.status })
    }
    if (!response.body) throw new LlmError('ADP API returned no response body', 'EMPTY_RESPONSE')
    yield* translate(parseSse(response.body, onComment))
  }
}

export async function resolveGatewayApiKey(
  adp: AdpService,
  pkg: string,
): Promise<string> {
  try {
    const raw = await adp.resolveGatewayKey()
    return assertUsableApiKey(raw, pkg, adp.gatewayKeyRef())
  } catch (error) {
    if (error instanceof AdpError && error.code === MISSING_CREDENTIAL) {
      throw new LlmError(error.message, MISSING_CREDENTIAL)
    }
    if (error instanceof AdpError && error.code === INVALID_CREDENTIAL) {
      throw new LlmError(error.message, INVALID_CREDENTIAL)
    }
    if (error instanceof LlmError) throw error
    throw error
  }
}

export { resolveRetryPolicy }
