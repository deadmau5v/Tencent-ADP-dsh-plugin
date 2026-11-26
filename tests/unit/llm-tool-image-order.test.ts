import { describe, expect, it } from 'vitest'
import type { GenerateOptions } from '@deepseek-ai/dsh-llm'
import { serializeMessages, type ImageSerializationContext } from '../../src/llm/serialize.ts'

function serialize(messages: unknown[], images?: ImageSerializationContext) {
  return serializeMessages({ model: 'TCADP/kimi-k3.1-pro', messages } as GenerateOptions, images)
}

const ref = { attachmentId: 'sha256:img1', mediaType: 'image/jpeg', bytes: 10, width: 8, height: 8, name: 'cover.jpg' }
const imageContext: ImageSerializationContext = {
  versions: new Map([['sha256:img1', { width: 8, height: 8, mediaType: 'image/jpeg', data: new Uint8Array([1, 2, 3]) }]]),
  resolveImageAccess: () => undefined,
}

/** Wire ordering accepted by OpenAI-shaped MaaS routes. */
function assertWireOrder(wire: Array<Record<string, unknown>>): void {
  const at = wire.findIndex((m) => m.role === 'tool')
  if (at === -1) return
  let sawUserAfterTool = false
  for (const message of wire.slice(at)) {
    if (message.role === 'tool') {
      if (sawUserAfterTool) throw new Error('tool message emitted after a user message in the same tool group')
      continue
    }
    if (message.role === 'user') sawUserAfterTool = true
  }
}

describe('tool-result image ordering', () => {
  it('keeps every tool message contiguous and appends reply images afterwards', () => {
    const wire = serialize([
      {
        role: 'assistant',
        content: [
          { type: 'tool-call', id: 'call_a', name: 'read', arguments: '{"file_path":"a.md"}' },
          { type: 'tool-call', id: 'call_b', name: 'read_image', arguments: '{"file_path":"cover.jpg"}' },
          { type: 'tool-call', id: 'call_c', name: 'grep', arguments: '{"pattern":"x"}' },
        ],
      },
      { role: 'tool', toolCallId: 'call_a', content: [{ type: 'text', text: 'article body' }] },
      {
        role: 'tool',
        toolCallId: 'call_b',
        content: [
          { type: 'text', text: 'image/jpeg image, 8x8 px, 10 bytes' },
          { type: 'image', attachment: ref },
        ],
      },
      { role: 'tool', toolCallId: 'call_c', content: [{ type: 'text', text: 'No matches found' }] },
    ], imageContext) as Array<Record<string, unknown>>

    expect(() => assertWireOrder(wire)).not.toThrow()
    expect(wire.map((m) => m.role)).toEqual(['assistant', 'tool', 'tool', 'tool', 'user'])

    const reply = wire.at(-1) as { content: Array<Record<string, unknown>> }
    expect(reply.content.some((part) => part.type === 'image_url')).toBe(true)
  })

  it('groups images from parallel tool results into one reply message', () => {
    const wire = serialize([
      {
        role: 'assistant',
        content: [
          { type: 'tool-call', id: 'call_a', name: 'read_image', arguments: '{}' },
          { type: 'tool-call', id: 'call_b', name: 'read_image', arguments: '{}' },
        ],
      },
      { role: 'tool', toolCallId: 'call_a', content: [{ type: 'image', attachment: ref }] },
      { role: 'tool', toolCallId: 'call_b', content: [{ type: 'image', attachment: ref }] },
    ], imageContext) as Array<Record<string, unknown>>

    expect(wire.map((m) => m.role)).toEqual(['assistant', 'tool', 'tool', 'user'])
    const reply = wire.at(-1) as { content: Array<Record<string, unknown>> }
    expect(reply.content.filter((part) => part.type === 'image_url')).toHaveLength(2)
  })
})
