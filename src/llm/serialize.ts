/**
 * Serialize harness messages into ADP's OpenAI-shaped gateway.
 * Matches `@deepseek-ai/dsh-llm-deepseek` wire rules so Hunyuan / DeepSeek /
 * Kimi / GLM on the same host all survive a multi-step tool loop.
 */
import type { ContentBlock, GenerateOptions, Message, ToolSchema } from '@deepseek-ai/dsh-llm'
import * as dshLlm from '@deepseek-ai/dsh-llm'
import { LlmError } from '@deepseek-ai/dsh-llm'
import { TEXT_ONLY_WIRE_MODELS } from '../core/models.ts'

export interface PreparedImageVersion {
  width: number
  height: number
  mediaType: string
  data: Uint8Array
  bytes?: number
}

export interface ImageSerializationContext {
  versions: Map<string, PreparedImageVersion>
  resolveImageAccess: (ref: Record<string, unknown>) => { readonlyPath: string } | undefined
}

const requestImageHandleTextFn = (dshLlm as {
  requestImageHandleText?: (
    ref: unknown,
    version: { width: number; height: number },
    access?: { readonlyPath: string },
  ) => string
}).requestImageHandleText

const offloadedImageTextFn = (dshLlm as {
  offloadedImageText?: (
    ref: unknown,
    access?: { readonlyPath: string },
  ) => string
}).offloadedImageText

function fallbackImageHandleText(
  ref: Record<string, unknown>,
  version?: { width: number; height: number; mediaType?: string },
  access?: { readonlyPath: string },
): string {
  const id = String(ref.attachmentId ?? '')
  const name = typeof ref.name === 'string' && ref.name ? `${JSON.stringify(ref.name)} (${id})` : id
  const w = version?.width ?? Number(ref.width ?? 0)
  const h = version?.height ?? Number(ref.height ?? 0)
  const mime = version?.mediaType ?? String(ref.mediaType ?? 'image/webp')
  const preview = `Image ${name}; request preview ${w}x${h}px.`
  if (access?.readonlyPath) {
    return `${preview} Normalized copy (read-only; may be resized or re-encoded): ${JSON.stringify(access.readonlyPath)} (${w}x${h}px, ${mime}).`
  }
  return preview
}

function serializeUserContent(
  blocks: ContentBlock[],
  model: string,
  images?: ImageSerializationContext,
): string | Array<Record<string, unknown>> {
  const hasImage = blocks.some((b) => (b as { type: string }).type === 'image')
  if (!hasImage) return flattenText(blocks)

  const parts: Array<Record<string, unknown>> = []
  const textOnlyWire = TEXT_ONLY_WIRE_MODELS.has(model)

  for (const block of blocks) {
    const b = block as { type: string; text?: string; attachment?: Record<string, unknown>; offloaded?: boolean; url?: string; data?: string; mimeType?: string; mediaType?: string }
    if (b.type === 'text') {
      if (b.text && b.text.length > 0) {
        parts.push({ type: 'text', text: b.text })
      }
      continue
    }
    if (b.type === 'image') {
      if (b.attachment) {
        const ref = b.attachment
        const id = String(ref.attachmentId ?? '')
        const access = images?.resolveImageAccess(ref)
        const version = images?.versions.get(id)
        if (b.offloaded || !version || textOnlyWire) {
          const text = typeof offloadedImageTextFn === 'function' && b.offloaded
            ? offloadedImageTextFn(ref, access)
            : typeof requestImageHandleTextFn === 'function' && version
              ? requestImageHandleTextFn(ref, version, access)
              : fallbackImageHandleText(ref, version, access)
          parts.push({ type: 'text', text })
        } else {
          const handleText = typeof requestImageHandleTextFn === 'function'
            ? requestImageHandleTextFn(ref, version, access)
            : fallbackImageHandleText(ref, version, access)
          parts.push({ type: 'text', text: handleText })
          const b64 = Buffer.from(version.data).toString('base64')
          parts.push({
            type: 'image_url',
            image_url: { url: `data:${version.mediaType};base64,${b64}` },
          })
        }
        continue
      }
      // Direct base64 or URL image block (if passed in tests or direct calls)
      if (!textOnlyWire && (b.url || b.data)) {
        const url = b.url ?? `data:${b.mimeType ?? b.mediaType ?? 'image/png'};base64,${b.data}`
        parts.push({ type: 'image_url', image_url: { url } })
      }
    }
  }

  if (parts.length === 0) return ''
  if (parts.every((p) => p.type === 'text')) {
    return parts.map((p) => String(p.text ?? '')).join('\n')
  }
  return parts
}

function flattenText(blocks: ContentBlock[]): string {
  return blocks.filter((b) => b.type === 'text').map((b) => (b as { text: string }).text).join('')
}

function flattenReasoning(blocks: ContentBlock[]): string {
  return blocks.filter((b) => b.type === 'reasoning').map((b) => (b as { text: string }).text).join('')
}

interface ToolReply {
  toolCallId: string
  content: ContentBlock[]
  isError?: boolean
}

/**
 * Emit one assistant turn's tool replies. Every `tool` message must stay
 * contiguous directly after the assistant message that requested it, so reply
 * images become one follow-up user message instead of being interleaved.
 * MaaS rejects the whole request ("INVALID_REQUEST") when a `user` message
 * sits between two `tool` messages.
 */
function pushToolReplies(
  wire: unknown[],
  replies: ToolReply[],
  model: string,
  images?: ImageSerializationContext,
): void {
  const imageBlocks: ContentBlock[] = []
  for (const reply of replies) {
    const replyImages = reply.content.filter((b) => (b as { type: string }).type === 'image')
    wire.push({
      role: 'tool',
      tool_call_id: reply.toolCallId,
      content: flattenText(reply.content)
        || (reply.isError ? 'error' : replyImages.length > 0 ? '(image attached in the following message)' : '(no output)'),
    })
    imageBlocks.push(...replyImages)
  }
  if (imageBlocks.length === 0) return
  const serialized = serializeUserContent(imageBlocks, model, images)
  wire.push({
    role: 'user',
    content: Array.isArray(serialized)
      ? [{ type: 'text', text: 'Attached image(s) from the tool result above:' }, ...serialized]
      : serialized,
  })
}

/**
 * Serialize one assistant message (text + reasoning + tool calls).
 * Returns `undefined` for a turn carrying nothing: providers reject an
 * assistant message that has neither content nor tool calls.
 */
function serializeAssistant(message: Message): Record<string, unknown> | undefined {
  const text = flattenText(message.content)
  const reasoning = flattenReasoning(message.content)
  const toolCalls = message.content
    .filter((b) => b.type === 'tool-call')
    .map((b) => {
      const call = b as { type: 'tool-call'; id: string; name: string; arguments: string }
      return {
        id: call.id,
        type: 'function' as const,
        function: { name: call.name, arguments: call.arguments },
      }
    })

  if (text.length === 0 && reasoning.length === 0 && toolCalls.length === 0) return undefined

  return {
    role: 'assistant',
    // Text-less turns send "" — NEVER null. Pure tool-call turns: official
    // samples replay message.content as "" and some gateways (DeepSeek V4,
    // Kimi) reject null outright. A null here also bricks later turns of the
    // same session once it sits in history.
    content: text,
    // Thinking-mode passback: reasoning_content must return on tool-call
    // turns. Plain turns drop it to save tokens.
    ...toolCalls.length > 0 && reasoning.length > 0 ? { reasoning_content: reasoning } : {},
    ...toolCalls.length > 0 ? { tool_calls: toolCalls } : {},
  }
}

/**
 * Serialize the conversation. `tool-result` blocks become standalone
 * `{role: 'tool'}` messages. One assistant turn's replies are emitted as a
 * contiguous run so providers never see a `user` message wedged between two
 * `tool` messages; reply images follow that run as a single user message.
 */
export function serializeMessages(
  options: GenerateOptions,
  images?: ImageSerializationContext,
): unknown[] {
  const wire: unknown[] = []
  if (options.system) wire.push({ role: 'system', content: options.system })
  for (let index = 0; index < options.messages.length; index++) {
    const message = options.messages[index]!
    if (message.role === 'system') {
      wire.push({ role: 'system', content: flattenText(message.content) })
      continue
    }
    if (message.role === 'assistant') {
      const assistant = serializeAssistant(message)
      if (assistant !== undefined) wire.push(assistant)
      continue
    }
    // DSH 0.2 emits standalone tool-role messages; older releases embed
    // tool-result blocks in user messages. Normalize both into the same path.
    const current = message as unknown as ToolReply & { role: string }
    if (current.role === 'tool') {
      const replies: ToolReply[] = []
      let cursor = index
      while (cursor < options.messages.length) {
        const candidate = options.messages[cursor] as unknown as ToolReply & { role: string }
        if (candidate.role !== 'tool') break
        replies.push({ toolCallId: candidate.toolCallId, content: candidate.content, isError: candidate.isError })
        cursor++
      }
      index = cursor - 1
      pushToolReplies(wire, replies, options.model, images)
      continue
    }
    const toolResults = message.content.filter((b) => b.type === 'tool-result')
    const userBlocks = message.content.filter((b) => b.type !== 'tool-result')
    if (toolResults.length > 0) {
      // Replies answer the preceding assistant call, so they must come first.
      pushToolReplies(
        wire,
        toolResults.map((result) => {
          const block = result as unknown as { toolCallId: string; content: ContentBlock[]; isError?: boolean }
          return { toolCallId: block.toolCallId, content: block.content, isError: block.isError }
        }),
        options.model,
        images,
      )
    }
    const hasUserImage = userBlocks.some((b) => (b as { type: string }).type === 'image')
    const text = flattenText(userBlocks)
    if (text.length > 0 || hasUserImage) {
      wire.push({
        role: 'user',
        content: hasUserImage
          ? serializeUserContent(userBlocks, options.model, images)
          : text,
      })
    }
  }
  return wire
}

export function serializeTools(tools: ToolSchema[] | undefined): unknown[] | undefined {
  if (!tools?.length) return undefined
  return tools.map((tool) => ({
    type: 'function',
    function: {
      name: tool.name,
      description: tool.description,
      parameters: tool.parameters,
    },
  }))
}

export function serializeRequest(
  options: GenerateOptions,
  images?: ImageSerializationContext,
): Record<string, unknown> {
  if (options.stop?.length) {
    // ADP gateway honors stop; keep it. (DeepSeek adapter throws UNSUPPORTED for some options.)
  }
  return {
    model: options.model,
    stream: true,
    stream_options: { include_usage: true },
    messages: serializeMessages(options, images),
    ...options.tools?.length ? { tools: serializeTools(options.tools) } : {},
    ...options.temperature !== undefined ? { temperature: options.temperature } : {},
    ...options.maxTokens !== undefined ? { max_tokens: options.maxTokens } : {},
    ...options.stop?.length ? { stop: options.stop } : {},
  }
}

export function httpErrorCode(status: number): string {
  if (status === 401 || status === 403) return 'INVALID_CREDENTIAL'
  if (status === 429) return 'RATE_LIMIT'
  if (status === 400) return 'INVALID_REQUEST'
  if (status >= 500) return 'SERVER'
  return `HTTP_${status}`
}

export function throwIfUnsupported(options: GenerateOptions): void {
  void options
  void LlmError
}
