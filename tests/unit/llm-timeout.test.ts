import { afterEach, describe, expect, it, vi } from 'vitest'
import type { Context } from '@deepseek-ai/cordis'
import type { GenerateOptions, StreamChunk } from '@deepseek-ai/dsh-llm'
import type { AdpAdapter } from '../../src/llm/adapter.ts'
import { apply, type Config } from '../../src/llm/index.ts'

function setup(streamIdleTimeoutMs: unknown): AdpAdapter {
  let adapter!: AdpAdapter
  const ctx = {
    adp: {
      resolveGatewayKey: async () => 'sk-test',
      gatewayKeyRef: () => 'ADP_API_KEY',
      gatewayBaseURL: () => 'https://example.invalid',
    },
    llm: {
      registerAdapter: (_providers: string[], value: AdpAdapter) => { adapter = value },
      registerConfigurableProviders: () => {},
    },
    get: () => undefined,
  }
  apply(ctx as unknown as Context, { streamIdleTimeoutMs } as Config)
  return adapter
}

const options = { provider: 'adp', model: 'Hunyuan/hy3', messages: [] } as unknown as GenerateOptions

async function collect(adapter: AdpAdapter): Promise<StreamChunk[]> {
  const chunks: StreamChunk[] = []
  for await (const chunk of adapter.stream(options)) chunks.push(chunk)
  return chunks
}

afterEach(() => { vi.unstubAllGlobals() })

describe('ADP stream idle timeout configuration', () => {
  it('streams with a settings volatile reference instead of passing the reference to idleWatchdog', async () => {
    const fetchMock = vi.fn(async () => new Response('data: [DONE]\n\n', {
      headers: { 'content-type': 'text/event-stream' },
    }))
    vi.stubGlobal('fetch', fetchMock)
    const adapter = setup({ get: () => 300_000 })
    await expect(collect(adapter)).resolves.toBeInstanceOf(Array)
    expect(fetchMock).toHaveBeenCalledOnce()
  })
})
