import { describe, expect, it } from 'vitest'
import type { GenerateOptions } from '@deepseek-ai/dsh-llm'
import { serializeMessages } from '../../src/llm/serialize.ts'

function serialize(messages: unknown[]) {
  return serializeMessages({ model: 'TCADP/kimi-k3.1-pro', messages } as GenerateOptions)
}

describe('DSH current tool-role message compatibility', () => {
  it('pairs independent tool replies with their assistant call instead of converting replies into user messages', () => {
    expect(serialize([
      { role: 'assistant', content: [{ type: 'tool-call', id: 'call_1', name: 'bash', arguments: '{"command":"pwd"}' }] },
      { role: 'tool', toolCallId: 'call_1', content: [{ type: 'text', text: '/workspace' }] },
    ])).toEqual([
      { role: 'assistant', content: '', tool_calls: [{ id: 'call_1', type: 'function', function: { name: 'bash', arguments: '{"command":"pwd"}' } }] },
      { role: 'tool', tool_call_id: 'call_1', content: '/workspace' },
    ])
  })

  it('keeps consecutive replies to parallel calls as tool messages', () => {
    expect(serialize([
      { role: 'tool', toolCallId: 'call_1', content: [{ type: 'text', text: 'one' }] },
      { role: 'tool', toolCallId: 'call_2', content: [{ type: 'text', text: 'two' }] },
    ])).toEqual([
      { role: 'tool', tool_call_id: 'call_1', content: 'one' },
      { role: 'tool', tool_call_id: 'call_2', content: 'two' },
    ])
  })

  it('preserves non-empty fallbacks for empty and failed tool replies', () => {
    expect(serialize([
      { role: 'tool', toolCallId: 'empty', content: [] },
      { role: 'tool', toolCallId: 'failed', content: [], isError: true },
    ])).toEqual([
      { role: 'tool', tool_call_id: 'empty', content: '(no output)' },
      { role: 'tool', tool_call_id: 'failed', content: 'error' },
    ])
  })

  it('retains legacy embedded tool-result support', () => {
    expect(serialize([
      { role: 'user', content: [{ type: 'tool-result', toolCallId: 'legacy', content: [{ type: 'text', text: 'ok' }] }] },
    ])).toEqual([{ role: 'tool', tool_call_id: 'legacy', content: 'ok' }])
  })
})
