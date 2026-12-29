import clsx from 'clsx';
import { Bug } from 'lucide-react';
import { useTranslation } from 'react-i18next';
import type { GameServer } from '@/types/config';
import { raritySortRank } from '@/utils/fishRarity';
import { formatAppVersionTag } from '@/utils/fishingComparison';
import { formatDough, type FishingProfitSettings } from '@/utils/fishingProfit';
import { localizedCreatureName } from '@/utils/handbookCreatures';
import { estimateHarvestProfit, getHarvestSpeciesRarity, type HarvestSessionEntry } from '@/utils/harvestStats';
import { calcCatchesPerHour, formatDuration, formatTimeOnly, RadiantBadge } from './FishingReportPanel';
import { HandbookItemIcon } from './handbook/HandbookItemIcon';

interface Props {
  session: HarvestSessionEntry;
  server?: GameServer;
  profitSettings: FishingProfitSettings;
  knownRarity: Record<string, string>;
}

export function InsectSessionCard({ session, server, profitSettings, knownRarity }: Props) {
  const { t, i18n } = useTranslation();
  const patrol = session.mode === 'bug_patrol';
  const meta = session.meta ?? {};
  const end = session.ended_at || (session.status !== 'running' ? session.updated_at : null);
  const rate = calcCatchesPerHour(session.catches, session.duration_secs);
  const rarities = { ...knownRarity, ...session.species_rarity };
  const profit = estimateHarvestProfit('insect', {
    species: session.species,
    speciesRarity: rarities,
    radiantSpecies: session.radiant_species,
    unidentifiedCatches: session.unidentified_catches,
    durationSecs: session.duration_secs,
  }, profitSettings);
  const species = Object.entries(session.species ?? {})
    .filter(([, count]) => count > 0)
    .map(([name, count]) => ({
      name, count, rarity: getHarvestSpeciesRarity(name, 'insect', rarities[name]),
      radiant: session.radiant_species?.[name] ?? 0,
    }))
    .sort((a, b) => raritySortRank(a.rarity) - raritySortRank(b.rarity) || b.count - a.count);
  const status = session.status;
  const statusLabel = status === 'running' ? t('stats.harvest.sessions.running')
    : session.stop_reason || (status === 'stopped' ? t('stats.fishing.panel.sessions.stopped')
      : status === 'interrupted' ? t('stats.harvest.sessions.interrupted') : '');

  return (
    <article className="rounded-xl border border-border bg-bg-canvas/85 p-3.5 space-y-2.5 tabular-nums transition-[border-color] duration-150 hover:border-border-strong">
      <div className="flex flex-wrap items-center gap-2 text-reading">
        <span className="font-mono text-xs text-text-muted">
          {formatTimeOnly(session.started_at, server)}{end && ` – ${formatTimeOnly(end, server)}`}
        </span>
        <span className="mp-pill mp-pill-accent">
          {t(patrol ? 'stats.harvest.sessions.patrol' : 'stats.harvest.sessions.tag')}
        </span>
        {session.app_version && (
          <span className="mp-pill mp-pill-neutral font-mono">{formatAppVersionTag(session.app_version)}</span>
        )}
        <span className="font-semibold text-text-primary">
          {t('stats.harvest.sessions.caught', { n: session.catches })}
          {typeof meta.swings === 'number' && ` / ${t('stats.harvest.sessions.swings', { n: meta.swings })}`}
        </span>
        {statusLabel && (
          <span className={clsx('mp-pill', status === 'running' ? 'mp-pill-ok'
            : status === 'interrupted' ? 'mp-pill-warn' : 'mp-pill-neutral')}>{statusLabel}</span>
        )}
      </div>
      {patrol && (
        <dl className="flex flex-wrap gap-x-4 gap-y-1 rounded-lg bg-bg-subtle px-3 py-2 text-xs">
          <div className="flex gap-1.5">
            <dt className="text-text-muted">{t('stats.harvest.sessions.direction')}</dt>
            <dd className="font-medium text-text-primary">{t('stats.harvest.sessions.clockwise')}</dd>
          </div>
          {typeof meta.calibrated === 'boolean' && (
            <div className="flex gap-1.5">
              <dt className="text-text-muted">{t('stats.harvest.sessions.calibration')}</dt>
              <dd className="font-medium text-text-primary">{t(meta.calibrated ? 'stats.harvest.sessions.sixPonds' : 'stats.harvest.sessions.defaultTurn')}</dd>
            </div>
          )}
          {typeof meta.auto_eat === 'boolean' && (
            <div className="flex gap-1.5">
              <dt className="text-text-muted">{t('stats.harvest.sessions.autoEat')}</dt>
              <dd className="font-medium text-text-primary">{t(meta.auto_eat ? 'stats.harvest.sessions.enabled' : 'stats.harvest.sessions.disabled')}</dd>
            </div>
          )}
        </dl>
      )}
      <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-text-secondary">
        <span>{t('stats.harvest.sessions.elapsed', { duration: formatDuration(session.duration_secs) })}</span>
        {rate > 0 && <span className="font-medium text-accent">{t('stats.harvest.sessions.rate', { n: rate })}</span>}
        {profit.pricedCount > 0 && (
          <span className="font-semibold text-text-primary">
            {t('stats.fishing.panel.sessions.profitEstimate', { n: formatDough(profit.directWeighted) })}
          </span>
        )}
        {(session.gold_rarity_catches ?? 0) > 0 && <span className="font-semibold mp-rarity-gold">{t('stats.harvest.common.goldCount', { n: session.gold_rarity_catches })}</span>}
        {(session.purple_catches ?? 0) > 0 && <span className="font-semibold mp-rarity-purple">{t('stats.harvest.common.purpleCount', { n: session.purple_catches })}</span>}
        {(session.radiant_catches ?? 0) > 0 && <span className="font-semibold mp-rarity-radiant">{t('stats.harvest.common.radiantCount', { n: session.radiant_catches })}</span>}
        {(session.new_catches ?? 0) > 0 && <span className="text-accent">{t('stats.harvest.common.newCount', { n: session.new_catches })}</span>}
        {typeof meta.eats === 'number' && <span>{t('stats.fishing.panel.sessions.eats', { n: meta.eats })}</span>}
        {typeof meta.turns === 'number' && <span>{t('stats.harvest.sessions.turns', { n: meta.turns })}</span>}
      </div>
      <div className="flex flex-wrap gap-1.5 empty:hidden">
        {species.map(({ name, count, rarity, radiant }) => (
          <span key={name} className={clsx(
            'mp-fish-chip inline-flex h-7 items-center gap-1.5 rounded-lg border pl-1 pr-2 text-xs font-medium tabular-nums',
            rarity === 'gold' ? 'mp-chip-gold' : rarity === 'purple' ? 'mp-chip-purple'
              : 'border-border bg-bg-elevated text-text-secondary',
          )}>
            <HandbookItemIcon name={name} size={18} rounded className="shrink-0 ring-1 ring-current/20"
              fallbackIcon={<Bug size={13} />} />
            <span>{localizedCreatureName(name, i18n.language)}</span>
            <RadiantBadge count={radiant} />
            <strong className="font-semibold">×{count}</strong>
            {session.catches > 0 && <span className="opacity-80">{(count * 100 / session.catches).toFixed(1)}%</span>}
          </span>
        ))}
        {(session.unidentified_catches ?? 0) > 0 && (
          <span className="mp-pill mp-pill-neutral">{t('stats.fishing.panel.sessions.unidentified', { n: session.unidentified_catches })}</span>
        )}
      </div>
    </article>
  );
}
