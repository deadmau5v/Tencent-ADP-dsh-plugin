import type { Context } from '@deepseek-ai/cordis'
import { ADP_CORE_SETTINGS_NS } from '../core/settings-ns.ts'
import { AdpCredentialsCard, type ConnectionFace, type RemoteFace } from './AdpCredentialsCard.tsx'
import { ADP_LOCALE_NS, dictionaries, type Translate } from './locales.ts'

export const name = '@tencentcloudadp/dsh-adp'
export const inject = ['slots', 'connection', 'locale']

type ClientSlots = {
  inject: (slot: string, factory: () => unknown) => void
  register: (
    options: { name: string; key?: string; id?: string; locale?: string },
    component: unknown,
  ) => unknown
}

type LocaleFace = {
  register: (ns: string, dicts: typeof dictionaries) => () => void
}

type AdpCard = (props: { t: Translate }) => JSX.Element

function CredentialsBound(
  ctx: Context,
  variant: 'settings' | 'bundle',
  remote: RemoteFace | undefined,
): AdpCard {
  return function AdpCredentialsBound({ t }: { t: Translate }) {
    return (
      <AdpCredentialsCard
        connection={ctx.get('connection') as ConnectionFace | undefined}
        remote={remote}
        variant={variant}
        defaultOpen={variant === 'bundle'}
        t={t}
      />
    )
  }
}

/**
 * Browser half: the credentials card on whichever Plugins surface this DSH
 * release serves. Host `adp-core` already loads this package, so `dsh.client`
 * on package.json is enough — no extra loader row.
 *
 * - DSH 0.2 ships `configForms` and renders a bundle's own configuration into
 *   the Plugins panel's keyed `plugins.bundle.config` slot, keyed by the
 *   package name. Credential reads and writes go through `remote.credentials`,
 *   so the card is registered only once that namespace is injected.
 * - DSH 0.1 has no `configForms`; it lists settings namespaces in
 *   Settings → Plugins through the keyed `settings.plugin.item` slot and reads
 *   credentials from the connection service instead.
 */
export function apply(ctx: Context): void {
  const locale = ctx.get('locale') as LocaleFace | undefined
  if (locale) {
    ctx.effect(() => locale.register(ADP_LOCALE_NS, dictionaries), 'adp: credentials card dictionaries')
  }
  const slots = (ctx as Context & { slots: ClientSlots }).slots

  if (ctx.get('configForms') === undefined) {
    slots.inject('settings.plugin.item', () =>
      slots.register(
        { name: 'settings.plugin.item', key: ADP_CORE_SETTINGS_NS, id: ADP_CORE_SETTINGS_NS, locale: ADP_LOCALE_NS },
        CredentialsBound(ctx, 'settings', undefined),
      ))
    return
  }

  // Cordis refuses a dotted service read that the fiber did not inject, so the
  // card waits for the namespace it actually uses.
  ctx.inject(['remote.credentials'], (remoteCtx) => {
    const remote = remoteCtx.get('remote') as RemoteFace | undefined
    slots.inject('plugins.bundle.config', () =>
      slots.register(
        { name: 'plugins.bundle.config', key: name, locale: ADP_LOCALE_NS },
        CredentialsBound(remoteCtx, 'bundle', remote),
      ))
  })
}
