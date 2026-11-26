import { describe, expect, it, vi } from 'vitest'
import type { Context } from '@deepseek-ai/cordis'
import { BUILTIN_MODELS } from '../../src/core/models.ts'
import type { AdpAdapter } from '../../src/llm/adapter.ts'
import { apply, Config, type ModelConfig } from '../../src/llm/index.ts'

function setup(models: unknown, listModels = vi.fn(async () => [
  { id: 'existing/model', name: 'Existing Model', contextWindow: 123456, inputModalities: ['text'] as const },
])) {
  let adapter!: AdpAdapter
  const ctx = {
    adp: { listModels },
    llm: {
      registerAdapter: (_providers: string[], value: AdpAdapter) => { adapter = value },
      registerConfigurableProviders: vi.fn(),
    },
    get: () => undefined,
  }
  apply(ctx as unknown as Context, { models } as Config)
  return adapter
}

describe('ADP configurable model catalog', () => {
  it('offers GLM-5.4 instead of GLM-5.3 in the fallback catalog', async () => {
    const models = await setup([], vi.fn(async () => [])).listModels('adp')
    expect(models).toContainEqual(expect.objectContaining({
      id: 'TCADP/glm-5.4', name: 'GLM-5.4', inputModalities: ['text', 'image'],
    }))
    expect(models.some((model) => model.id === 'TCADP/glm-5.3')).toBe(false)
  })

  it('adds release HY4 while preserving the live catalog', async () => {
    const adapter = setup([{ id: 'Hunyuan/hy4', name: 'Hunyuan Hy4' }])
    const models = await adapter.listModels('adp')
    expect(models.map((model) => model.id)).toEqual(['existing/model', 'Hunyuan/hy4'])
    expect(models[1]).toMatchObject({ provider: 'adp', name: 'Hunyuan Hy4' })
    expect(await adapter.resolveModel('adp', 'Hunyuan/hy4')).toMatchObject({ name: 'Hunyuan Hy4' })
  })

  it('overrides by ID without duplicates and preserves unspecified metadata', async () => {
    const adapter = setup([{ id: 'existing/model', name: 'Renamed' }, { id: 'existing/model', contextWindow: 654321 }])
    expect(await adapter.listModels('adp')).toEqual([
      { provider: 'adp', id: 'existing/model', name: 'Renamed', inputModalities: ['text'] },
    ])
    expect(await adapter.resolveModel('adp', 'existing/model')).toMatchObject({ context: { contextWindow: 654321 } })
  })

  it('reads volatile model settings on every lookup', async () => {
    let models: ModelConfig[] = [{ id: 'Hunyuan/hy4' }]
    const adapter = setup({ get: () => models })
    expect((await adapter.listModels('adp'))[1]?.name).toBe('Hunyuan/hy4')
    models = [{ id: 'Hunyuan/hy4', name: 'HY4', inputModalities: ['text'] }]
    expect((await adapter.listModels('adp'))[1]).toMatchObject({ name: 'HY4', inputModalities: ['text'] })
  })

  it.each(['empty', 'error'])('keeps configured models with an %s catalog', async (mode) => {
    const listModels = vi.fn(async () => {
      if (mode === 'error') throw new Error('catalog unavailable')
      return []
    })
    const adapter = setup([{ id: 'Hunyuan/hy4', name: 'HY4' }], listModels)
    const models = await adapter.listModels('adp')
    expect(models.map((model) => model.id)).toEqual([...BUILTIN_MODELS.map((model) => model.id), 'Hunyuan/hy4'])
  })

  it('validates model IDs and metadata', () => {
    expect(Config({ models: [{ id: 'Hunyuan/hy4' }] }).models).toEqual([{ id: 'Hunyuan/hy4' }])
    for (const model of [{ id: '' }, { id: ' hy4 ' }, { id: 'hy4', contextWindow: -1 }, { id: 'hy4', inputModalities: [] }]) {
      expect(() => Config({ models: [model] })).toThrow()
    }
  })
})
