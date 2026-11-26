import './env.ts'
import { describe, expect, it } from 'vitest'
import type { GenerateOptions, Message, StreamChunk } from '@deepseek-ai/dsh-llm'
import { AdpAdapter } from '../../src/llm/adapter.ts'
import type { AdpService } from '../../src/core/service.ts'

const required = ['ADP_API_KEY'] as const
const missing = required.filter((name) => !process.env[name])

const PNG_1X1 = Uint8Array.from(
  Buffer.from(
    'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==',
    'base64',
  ),
)

function adapter(): AdpAdapter {
  const adp = {
    gatewayBaseURL: () => 'https://api.adp.cloud.tencent.com',
    gatewayKeyRef: () => 'ADP_API_KEY',
    resolveGatewayKey: async () => process.env.ADP_API_KEY!,
    listModels: async () => [],
  } as unknown as AdpService
  return new AdpAdapter({
    adp: () => adp,
    models: async () => [],
    resolveApiKey: async () => process.env.ADP_API_KEY!,
    retryPolicy: { attempts: 1, baseDelayMs: 1, maxDelayMs: 1, jitter: false } as never,
    streamIdleTimeoutMs: 60_000,
    resolveAttachments: () => ({
      readImageRequest: async () => ({ width: 1, height: 1, mediaType: 'image/png', data: PNG_1X1 }),
      imageHostPath: () => undefined,
    }),
  })
}

function imageRef(id: string) {
  return { attachmentId: id, mediaType: 'image/png', bytes: PNG_1X1.byteLength, width: 1, height: 1, name: 'probe.png' }
}

async function drain(options: GenerateOptions): Promise<StreamChunk[]> {
  const chunks: StreamChunk[] = []
  for await (const chunk of adapter().stream(options)) chunks.push(chunk)
  return chunks
}

const tools = [{
  name: 'read_image',
  description: 'read an image file',
  parameters: { type: 'object', properties: { path: { type: 'string' } }, required: ['path'] },
}]

describe('gateway accepts parallel tool replies that carry images', () => {
  it.skipIf(missing.length > 0)('streams once replies stay contiguous and images follow them', async () => {
    const callA = { type: 'tool-call', id: 'call_a', name: 'read_image', arguments: '{"path":"a.png"}' } as const
    const callB = { type: 'tool-call', id: 'call_b', name: 'read_image', arguments: '{"path":"b.png"}' } as const
    const messages = [
      { role: 'user', content: [{ type: 'text', text: 'look at both images' }] },
      { role: 'assistant', content: [callA, callB] },
      { role: 'tool', toolCallId: 'call_a', content: [{ type: 'image', attachment: imageRef('sha256:probe-a') }] },
      {
        role: 'tool',
        toolCallId: 'call_b',
        content: [
          { type: 'text', text: 'probe.png' },
          { type: 'image', attachment: imageRef('sha256:probe-b') },
        ],
      },
    ] as unknown as Message[]

    const chunks = await drain({
      provider: 'adp',
      model: 'TCADP/kimi-k3.1-pro',
      messages,
      tools,
      maxTokens: 32,
    } as GenerateOptions)

    expect(chunks.length).toBeGreaterThan(0)
  })
})
