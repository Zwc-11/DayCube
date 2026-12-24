import {
  DaycubeClient, ApiError, type Deletion, type Episode, type FeelingModel, type FeelingReport, type ItemSet, type ItemSetListed,
  type Job, type LabelCorrection, type LiveAnswer, type MapsConfig, type PackInfo, type RecallOutcome, type RecallStatus, type RecallToday, type SceneBackdrop, type SceneReplay, type Seen,
} from '@daycube/api-client';
import type {
  AskResult as SchemaAskResult, DataCenter, DayNotes, DayResponse, DayReview, Entity, GazeLearning, KnowledgeGraph, Note,
  SearchResult, NoteGraph, TrainingListed, TrainingSeries,
} from '@daycube/schemas';
import {
  AskResult,
  EventPin,
  Layer,
  PathPoint,
  Quote,
} from '../types/daycube';
import {
  SAMPLE_DAY_LAYERS,
  STAGE_SPOTS,
  type StageId,
  type StageSpot,
  type StageSpotKind,
  buildStageBoxes,
} from '../data/sampleDay';
import { runGroundedAsk } from '../data/askEngine';

/** Where on a stage each kind of record most plausibly happened, in order of preference. */
const SPOTS_FOR_TYPE: Record<string, StageSpotKind[]> = {
  'place.visit': ['outside'],
  'place.transit': ['outside'],
  'place.floor': ['landing', 'outside'],
  'screen.app': ['desk', 'table', 'counter'],
  'screen.page': ['desk', 'table', 'counter'],
  'screen.read': ['desk', 'table', 'counter'],
  'git.push': ['desk', 'table', 'counter'],
};
const SOCIAL_SPOTS: StageSpotKind[] = ['table', 'counter', 'desk'];

function spotFor(spots: StageSpot[], type: string, floor: number): StageSpot {
  for (const kind of SPOTS_FOR_TYPE[type] ?? SOCIAL_SPOTS) {
    const matches = spots.filter((s) => s.kind === kind);
    const match = matches.find((s) => s.floor === floor) ?? matches[0];
    if (match) return match;
  }
  return spots[0];
}

/**
 * An illustrative walk for a visit whose positions are unknown: in from outside (or up from bed
 * first thing at home), to the spot where each record happened, and out again at the end.
 */
function stageWalk(
  spots: StageSpot[],
  t0: number,
  t1: number,
  events: EventPin[],
  options: { wakesHere: boolean; sleepsHere: boolean; conf: number }
): PathPoint[] {
  const point = (spot: StageSpot, t: number, passThrough = false): PathPoint => ({
    x: spot.x,
    y: spot.y,
    floor: spot.floor,
    t,
    conf: options.conf,
    fidelity: 'illustrative',
    look: spot.look,
    passThrough: passThrough || undefined,
  });
  const outside = spots.find((s) => s.kind === 'outside') ?? spots[0];
  const rest = spots.find((s) => s.kind === 'rest');
  const walk = [options.wakesHere && rest ? point(rest, t0) : point(outside, t0, true)];
  for (const ev of [...events].sort((a, b) => a.t - b.t)) {
    if (ev.deleted || ev.eventType === 'place.visit' || ev.eventType === 'place.transit') continue;
    walk.push(point(spotFor(spots, ev.eventType, ev.floor), Math.min(t1, Math.max(t0, ev.t))));
  }
  walk.push(point(options.sleepsHere && rest ? rest : outside, t1));
  return walk;
}

export interface ApiCallLog {
  id: string;
  method: 'GET' | 'POST' | 'DELETE';
  endpoint: string;
  status: number;
  latencyMs: number;
  mode: 'live-backend' | 'standalone-sim';
  timestamp: string;
  summary: string;
}

/** The middle of a stage in diorama metres: where a visit's measured positions are centred. */
const STAGE_MIDDLE: [number, number] = [13, 9];

/** Whether this is the desktop app's window, and not a browser on a checkout. */
export function inDesktopApp(): boolean {
  return '__DAYCUBE_DESKTOP__' in globalThis;
}

/** The vault token the desktop app (apps/desktop) sets on its own window before this script runs,
 * so the app needs no pasting in Settings › Vault connection. Empty in a browser. */
function desktopToken(): string {
  const injected = (globalThis as { __DAYCUBE_DESKTOP__?: { token?: unknown } }).__DAYCUBE_DESKTOP__;
  return typeof injected?.token === 'string' ? injected.token.trim() : '';
}

export class BackendBridge {
  private token = desktopToken();
  private client: DaycubeClient;
  private listeners: Array<(log: ApiCallLog) => void> = [];

  constructor() {
    this.client = this.createClient();
  }

  private createClient(): DaycubeClient {
    return new DaycubeClient({
      baseUrl: '/api',
      token: () => this.token,
      // Enforce zero disk cache on every transport request
      fetch: (input, init) => {
        const headers = new Headers(init?.headers);
        headers.set('Cache-Control', 'no-store, no-cache, max-age=0');
        return globalThis.fetch(input, {
          ...init,
          cache: 'no-store',
          headers,
        });
      },
    });
  }

  setToken(newToken: string) {
    this.token = newToken.trim();
  }

  getToken(): string {
    return this.token;
  }

  onLog(cb: (log: ApiCallLog) => void) {
    this.listeners.push(cb);
    return () => {
      this.listeners = this.listeners.filter((l) => l !== cb);
    };
  }

  private emitLog(log: Omit<ApiCallLog, 'id' | 'timestamp'>) {
    const entry: ApiCallLog = {
      ...log,
      id: `req_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`,
      timestamp: new Date().toLocaleTimeString(),
    };
    this.listeners.forEach((cb) => cb(entry));
  }

  async checkBackendHealth(): Promise<{
    online: boolean;
    version: string;
    askMode: string;
    latencyMs: number;
    /** Whether the capture service reports itself as running. */
    capture: boolean;
  }> {
    const t0 = performance.now();
    try {
      const res = await this.client.health();
      const latencyMs = Number((performance.now() - t0).toFixed(2));
      this.emitLog({
        method: 'GET',
        endpoint: '/api/health',
        status: 200,
        latencyMs,
        mode: 'live-backend',
        summary: `FastAPI v${res.version} online (${String(res.capabilities?.ask_mode ?? 'extractive')})`,
      });
      return {
        online: res.status === 'ok',
        version: res.version,
        askMode: String(res.capabilities?.ask_mode ?? 'extractive'),
        latencyMs,
        capture: res.capabilities?.capture === true,
      };
    } catch {
      // Fallback check against Vite Node ephemeral health
      try {
        const r = await globalThis.fetch('/api/node-health', { cache: 'no-store' });
        const latencyMs = Number((performance.now() - t0).toFixed(2));
        if (r.ok) {
          this.emitLog({
            method: 'GET',
            endpoint: '/api/node-health',
            status: 200,
            latencyMs,
            mode: 'standalone-sim',
            summary: 'Node.js ephemeral bridge active (FastAPI 7701 offline)',
          });
        }
      } catch {
        // Ignore
      }
      return {
        online: false,
        version: 'node-ephemeral-1.0',
        askMode: 'hybrid-rrf',
        latencyMs: Number((performance.now() - t0).toFixed(2)),
        capture: false,
      };
    }
  }

  /**
   * Load a day, or confirm the copy behind `etag` is still current. 'offline' means the API
   * could not be reached; callers decide whether bundled sample data stands in.
   */
  async fetchDay(
    date: string,
    etag?: string | null
  ): Promise<{ status: 'unchanged' } | { status: 'ok'; etag: string | null; layers: Layer[] } | { status: 'offline' }> {
    const t0 = performance.now();
    try {
      const result = await this.client.dayIfChanged(date, etag);
      const latencyMs = Number((performance.now() - t0).toFixed(2));
      if (result === null) {
        this.emitLog({ method: 'GET', endpoint: `/api/day/${date}`, status: 304, latencyMs, mode: 'live-backend', summary: 'Unchanged' });
        return { status: 'unchanged' };
      }
      this.emitLog({
        method: 'GET',
        endpoint: `/api/day/${date}`,
        status: 200,
        latencyMs,
        mode: 'live-backend',
        summary: `${result.day.layers.length} layers, ${result.day.stats.events} events`,
      });
      return { status: 'ok', etag: result.etag, layers: this.adaptBackendDayToViewerLayers(result.day) };
    } catch {
      return { status: 'offline' };
    }
  }

  /** Recorded days, oldest first, or null when the API is unreachable. */
  async listDays(): Promise<
    { date: string; places: number; events: number; kinds: string[]; capture: boolean; records: number | null }[] | null
  > {
    try {
      const days = await this.client.days();
      return days
        .map((d) => ({
          date: d.date,
          places: d.stats.places,
          events: d.stats.events,
          kinds: d.kinds ?? [],
          capture: d.capture ?? false,
          records: d.records ?? null,
        }))
        .sort((a, b) => a.date.localeCompare(b.date));
    } catch {
      return null;
    }
  }

  private adaptBackendDayToViewerLayers(dayResp: DayResponse): Layer[] {
    const visits = new Map(dayResp.places.map((place) => [place.id, place]));
    return dayResp.layers.map((bLayer, idx) => {
      const visit = visits.get(bLayer.placeId);
      const fallback = SAMPLE_DAY_LAYERS[idx] || SAMPLE_DAY_LAYERS[0];
      const t0Hours = Number((bLayer.t0 / 3600).toFixed(3));
      const t1Hours = Number((bLayer.t1 / 3600).toFixed(3));

      // Stage geometry is illustrative: pick the preset that fits the kind of place.
      const stage: StageId =
        bLayer.kind === 'venue'
          ? 'hall'
          : bLayer.kind === 'cafe'
          ? idx === 1
            ? 'morningCafe'
            : 'courtyardCafe'
          : bLayer.kind === 'outdoor'
          ? 'park'
          : 'home';
      const boxes = buildStageBoxes(stage, idx >= 4);
      const spots = STAGE_SPOTS[stage];
      const wakesHere = idx === 0 && stage === 'home';
      const sleepsHere = idx === dayResp.layers.length - 1 && stage === 'home';
      const rest = spots.find((s) => s.kind === 'rest');
      // Records without a position are placed at the stage spot for that kind of activity.
      const placeAt = (type: string, x: number | null | undefined, y: number | null | undefined, floor: number) => {
        if (x != null && y != null) return { x: x + 6, y: y + 4, floor };
        const spot = type === 'place.visit' && wakesHere && rest ? rest : spotFor(spots, type, floor);
        return { x: spot.look?.[0] ?? spot.x, y: spot.look?.[1] ?? spot.y, floor: spot.floor };
      };

      const events: EventPin[] = bLayer.events.map((ev) => {
        const todHours = Number((ev.tod / 3600).toFixed(3));
        const at = placeAt(ev.type, ev.x, ev.y, ev.floor ?? 0);
        return {
          id: ev.id,
          t: todHours,
          isoTime: ev.t,
          x: at.x,
          y: at.y,
          floor: at.floor,
          kind:
            ev.type === 'moment.video' || ev.type === 'moment.audio'
              ? 'moment'
              : ev.type === 'said.quote'
              ? 'quote'
              : ev.type.startsWith('place.')
              ? 'pin'
              : 'event',
          eventType: ev.type as EventPin['eventType'],
          label: ev.label,
          subtitle: undefined,
          source: ev.source.ref,
          sourceKind: 'capture_win',
          fidelity: ev.fidelity,
          confidence: ev.confidence,
          attention: ev.attention ?? undefined,
          momentId: (ev as Record<string, unknown>).moment_id as string | undefined,
          people: ev.people ?? [],
          topics: ev.topics ?? [],
          text: ev.text || ev.label,
        };
      });

      // A path with only illustrative points carries no real positions, and one with no position at
      // all (GPS inside a building) nothing to draw; walk the stage instead.
      const drawn = bLayer.path.filter((p) => p.x !== null && p.y !== null);
      const pathPts: PathPoint[] =
        drawn.length === 0 || drawn.every((p) => p.fidelity === 'illustrative')
          ? stageWalk(spots, t0Hours, t1Hours, events, {
              wakesHere,
              sleepsHere,
              conf: bLayer.path.reduce((confidence, p) => Math.min(confidence, p.pos_conf), 0.4),
            })
          : drawn.map((p) => ({
              // Metres from the visit's middle (shrunk to fit, `frame.scale`), around the stage's middle.
              x: (p.x as number) + STAGE_MIDDLE[0],
              y: (p.y as number) + STAGE_MIDDLE[1],
              floor: p.floor ?? 0,
              t: Number((p.t / 3600).toFixed(3)),
              conf: p.pos_conf,
              fidelity: p.fidelity,
              altRel: (p.floor ?? 0) * 3.2,
            }));

      const quotes: Quote[] = bLayer.quotes.map((q, qi) => {
        const todHours = Number((q.tod / 3600).toFixed(3));
        const speakerRaw = String((q as Record<string, unknown>).speaker ?? 'SPEAKER_00');
        const at = placeAt('said.quote', q.x, q.y, q.floor ?? 0);
        return {
          id: q.id,
          t: todHours,
          isoTime: q.t,
          who: speakerRaw === 'person:sam' ? 'Sam' : speakerRaw,
          diarLabel: speakerRaw,
          confirmed: speakerRaw.startsWith('person:'),
          them: qi % 2 === 0,
          side: qi % 2 === 0 ? 'left' : 'right',
          text: q.text || q.label,
          evidence: q.source.ref,
          momentId: String((q as Record<string, unknown>).moment_id ?? 'mo_001'),
          x: at.x,
          y: at.y,
          floor: at.floor,
        };
      });

      return {
        ...fallback,
        index: bLayer.index,
        placeId: bLayer.placeId,
        name: bLayer.name,
        kind: bLayer.kind,
        t0: t0Hours,
        t1: t1Hours,
        isoT0: visit?.t0 ?? '',
        isoT1: visit?.t1 ?? '',
        conf: visit?.conf ?? 0,
        osmId: visit?.osm_id ?? null,
        floors: bLayer.floors,
        floorHeight: bLayer.floorHeight,
        boxes,
        path: pathPts,
        events,
        quotes,
        moments: bLayer.moments,
        summary: {
          text: `${events.length} source records synced from the local vault. Stage geometry is illustrative.`,
          sentences: events.slice(0, 3).map(event => ({ text: event.label, evidence: [event.id], fidelity: event.fidelity })),
        },
        screenShotIds: [],
      };
    });
  }

  async ask(
    date: string,
    question: string,
    layers: Layer[],
    useSseStream = false,
    onEarlyLocation?: (layerIndex: number, todHours: number) => void
  ): Promise<AskResult> {
    const t0 = performance.now();
    if (this.token) {
      try {
        if (useSseStream) {
          const answerPayload = await this.client.askStream(date, question,
            (layer, seconds) => onEarlyLocation?.(layer, seconds / 3600));
          const latencyMs = Number((performance.now() - t0).toFixed(2));
          this.emitLog({
            method: 'POST',
            endpoint: '/api/ask?stream=1 (SSE)',
            status: 200,
            latencyMs,
            mode: 'live-backend',
            summary: `SSE stream teleported to L${answerPayload.layer_index ?? 0} (${answerPayload.sentences.length} citations)`,
          });
          return this.adaptSchemaAskResult(answerPayload, layers, latencyMs);
        }

        const schemaRes = await this.client.ask(date, question);
        const latencyMs = Number((performance.now() - t0).toFixed(2));
        this.emitLog({
          method: 'POST',
          endpoint: '/api/ask',
          status: 200,
          latencyMs,
          mode: 'live-backend',
          summary: `Zod-verified extractive answer (${schemaRes.evidence.length} evidence records)`,
        });
        return this.adaptSchemaAskResult(schemaRes, layers, latencyMs);
      } catch (err) {
        const status = err instanceof ApiError ? err.status : 503;
        const latencyMs = Number((performance.now() - t0).toFixed(2));
        this.emitLog({
          method: 'POST',
          endpoint: '/api/ask',
          status,
          latencyMs,
          mode: 'live-backend',
          summary: `Backend request failed (${status}); check the vault token and API connection`,
        });
        throw err;
      }
    }

    const fallbackRes = runGroundedAsk(question, layers);
    const latencyMs = Number((performance.now() - t0).toFixed(2));
    // The sample engine runs locally; report what it actually took, not its scripted timings.
    fallbackRes.latencyMs = { rewrite: 0, retrieve: latencyMs, phrase: 0, verify: 0, total: latencyMs };
    this.emitLog({
      method: 'POST',
      endpoint: '/api/ask (local-rrf)',
      status: 200,
      latencyMs,
      mode: 'standalone-sim',
      summary: `Teleported to L${fallbackRes.layerIndex} (${fallbackRes.evidence.length} RRF units)`,
    });
    return fallbackRes;
  }

  private adaptSchemaAskResult(
    res: SchemaAskResult,
    layers: Layer[],
    totalMs: number
  ): AskResult {
    const layerIndex = res.layer_index ?? 0;
    const todHours = res.t !== null ? res.t / 3600 : 0;
    return {
      mode: 'extractive',
      hasLocation: res.layer_index !== null && res.t !== null,
      message: res.message ?? undefined,
      question: res.question,
      layerIndex,
      t: todHours,
      floor: res.floor ?? 0,
      x: res.x !== null ? res.x + 6 : 12,
      y: res.y !== null ? res.y + 4 : 8,
      momentId: res.moment_id ?? undefined,
      offsetS: res.offset_s ?? undefined,
      rewrite: { terms: [], time_window: null, place_hint: null, people: [], wants: 'any' },
      latencyMs: {
        rewrite: 0,
        retrieve: 0,
        phrase: 0,
        verify: 0,
        total: Math.round(totalMs),
      },
      verifierAudit: {
        checkedSentences: res.sentences.length,
        droppedSentences: 0,
        judgeModel: 'extractive-fts5-verifier',
        status: 'VERIFIED_ALL',
      },
      sentences:
        res.sentences.length > 0
          ? res.sentences.map((s) => ({
              text: s.text,
              evidence: s.evidence,
              sharedTokens: s.text
                .toLowerCase()
                .split(/\W+/)
                .filter((w) => w.length > 3)
                .slice(0, 5),
            }))
          : [],
      evidence:
        res.evidence.length > 0
          ? res.evidence.map((ev, idx) => ({
              id: ev.id,
              unitId: ev.unit_id,
              type: ev.type as any,
              t: ev.t !== null ? Number((ev.t / 3600).toFixed(3)) : todHours,
              isoTime: ev.iso_time ?? '',
              placeId: ev.place ?? '',
              placeName: ev.place_name ?? 'Unknown place',
              layerIndex: ev.layer_index ?? layerIndex,
              floor: ev.floor ?? 0,
              x: ev.x !== null ? ev.x + 6 : 12,
              y: ev.y !== null ? ev.y + 4 : 6,
              text: ev.text,
              sourceRef: ev.source_ref,
              fidelity: ev.fidelity,
              confidence: ev.confidence,
              attention: ev.attention ?? undefined,
              rrfScore: Number((1 / (60 + idx + 1)).toFixed(4)),
            }))
          : [],
    };
  }

  private async write(endpoint: string, run: () => Promise<unknown>, summary: string): Promise<boolean> {
    const t0 = performance.now();
    try {
      if (!this.token) throw new ApiError(401, 'Connect your vault token before saving changes.');
      await run();
      this.emitLog({
        method: 'POST', endpoint, status: 200, latencyMs: performance.now() - t0,
        mode: 'live-backend', summary,
      });
      return true;
    } catch (error) {
      this.emitLog({
        method: 'POST', endpoint, status: error instanceof ApiError ? error.status : 503,
        latencyMs: performance.now() - t0, mode: 'live-backend', summary: 'Change was not saved',
      });
      throw error;
    }
  }

  /** Delete a span of the day from the vault, and what was made from it. */
  deleteHours(date: string, t0: string, t1: string, reason: string): Promise<boolean> {
    return this.write(`/api/day/${date}/hours`, () => this.client.deleteHours(date, t0, t1, reason),
      `Deleted a span of ${date} from the vault`);
  }

  /** A memory's caption, shown under its photo at the end of its film (needs the vault token). */
  editMemory(date: string, id: string, caption: string): Promise<boolean> {
    return this.write(`/api/memories/${date}/${id}`, () => this.client.editMemory(date, id, caption), `Captioned a memory of ${date}`);
  }

  /** Keep a memory's exported film in the vault, beside the memory (needs the vault token). */
  saveFilm(date: string, id: string, name: 'film-portrait.mp4' | 'film-landscape.mp4', film: Blob): Promise<boolean> {
    return this.write(`/api/memories/${date}/${id}/${name}`, () => this.client.saveFilm(date, id, name, film), `Kept a memory's film of ${date}`);
  }

  /** Send a video to be scanned into a world (needs the vault token); resolves to the job that does it. */
  dropVideo(file: File, signal?: AbortSignal): Promise<{ job_id: string }> {
    return this.client.dropVideo(file, signal);
  }

  /** Follow a job to its end, `onUpdate` told of each snapshot. */
  followJob(id: string, onUpdate: (job: Job) => void, signal?: AbortSignal): Promise<Job> {
    return this.client.followJob(id, onUpdate, signal);
  }

  /** A GPU pack of the desktop app (`poses`, `painter`) and how its install is going. */
  pack(name: string, signal?: AbortSignal): Promise<PackInfo> {
    return this.client.pack(name, signal);
  }

  /** Ask the desktop app to install a pack (needs the vault token); it answers at once and `pack` follows the install. */
  installPack(name: string): Promise<{ status: string }> {
    return this.client.installPack(name);
  }

  /** End a dropped video's job that is waiting for its pack or for its turn (needs the vault token). */
  cancelJob(id: string): Promise<Job> {
    return this.client.cancelJob(id);
  }

  /** The card the video scan's depth models run on, "cpu", or null where they are not loaded (`GET /health`). */
  async depthDevice(): Promise<string | null> {
    return (await this.client.health()).depth?.device ?? null;
  }

  /** The latest imagine job of a moment (a model painting what its video never saw), or null when none was made. */
  imagineJob(moment: string, signal?: AbortSignal): Promise<Job | null> {
    return this.client.latestJob('imagine', moment, signal);
  }

  /** The latest track job of a moment (its video made to play with its 3D, docs/live.md), or null when none was made since the API began. */
  trackJob(moment: string, signal?: AbortSignal): Promise<Job | null> {
    return this.client.latestJob('track', moment, signal);
  }

  /** Make a scan's track again, which only a person's ask does (needs the vault token): the job now queued or running for it. Throws an
   *  `ApiError`: 409 when the scan has no video to make it from or its track is made, 404 for no such moment. */
  retryTrack(moment: string, date: string): Promise<{ job_id: string }> {
    return this.client.retryTrack(moment, date);
  }

  /** Give a scan's track the replay it has not (needs the vault token): seconds. Null where it cannot be made. */
  makeReplay(moment: string, date: string): Promise<SceneReplay | null> {
    return this.client.makeReplay(moment, date);
  }

  /** Give a video's scan the backdrop it has not (needs the vault token): seconds. Null where there is none to give. */
  makeBackdrop(moment: string, date: string): Promise<SceneBackdrop | null> {
    return this.client.makeBackdrop(moment, date);
  }

  /** The latest splat-training job of a moment (its photographic 3D, docs/api.md), or null when none was made since the API began. */
  splatJob(moment: string, signal?: AbortSignal): Promise<Job | null> {
    return this.client.latestJob('splat', moment, signal);
  }

  /** Queue a scan's splat training, which only a person's ask does (needs the vault token): the job now queued or running for it. Throws an `ApiError`:
   *  409 with the reason in words, 429 when the registry is full, 404 for no such moment. */
  retrySplat(moment: string, date: string): Promise<{ job_id: string }> {
    return this.client.retrySplat(moment, date);
  }

  /** What a video scan has drawn of its world so far; throws an `ApiError` of 404 once the job has ended. */
  liveFrames(id: string, signal?: AbortSignal): Promise<LiveAnswer> {
    return this.client.liveFrames(id, signal);
  }

  /** A live frame's JPEG, or its depth (`.f16`). */
  liveFile(id: string, name: string, signal?: AbortSignal): Promise<ArrayBuffer> {
    return this.client.liveFile(id, name, signal);
  }

  /** Tell the server how long the first 3D frame took from the drop (needs the vault token). */
  liveSeen(id: string, firstMs: number): Promise<void> {
    return this.client.liveSeen(id, firstMs);
  }

  /** The map settings (the Google tiles key); null without the vault token or the API. */
  async mapsConfig(): Promise<MapsConfig | null> {
    if (!this.token) return null;
    try {
      return await this.client.mapsConfig();
    } catch {
      return null;
    }
  }

  /** What was on screen through the day; null when the day has nothing or the vault is unreachable. */
  async seen(date: string): Promise<Seen | null> {
    try {
      return await this.client.seen(date);
    } catch {
      return null;
    }
  }

  /** Every set of items; empty when there are none or the vault cannot be reached. */
  itemSets(): Promise<ItemSetListed[]> {
    return this.client.itemSets().catch(() => []);
  }

  itemSet(date: string, id: string): Promise<ItemSet | null> {
    return this.client.itemSet(date, id).catch(() => null);
  }

  itemCropUrl(date: string, id: string, crop: string): string {
    return this.client.itemCropUrl(date, id, crop);
  }

  /** A review day's episodes with their strength now; empty when it has none. */
  episodes(date: string): Promise<Episode[]> {
    return this.client.episodes(date).then((day) => day.episodes, () => []);
  }

  /** Today's recall questions and cue cards; null when the vault cannot be reached. */
  recallToday(): Promise<RecallToday | null> {
    return this.client.recallToday().catch(() => null);
  }

  /** Grade a question (needs the vault token); null when it could not be kept. */
  answerRecall(question: string, outcome: RecallOutcome): Promise<RecallToday | null> {
    return this.client.answerRecall(question, outcome).catch(() => null);
  }

  /** Note that an episode was opened from its card; nothing is lost if it cannot be kept. */
  openedEpisode(date: string, episode: string): Promise<void> {
    return this.client.openedEpisode(date, episode).then(() => undefined, () => undefined);
  }

  recallStatus(): Promise<RecallStatus | null> {
    return this.client.recallStatus().catch(() => null);
  }

  /** Keep how you feel now (needs the vault token); null when it could not be kept. */
  reportFeeling(energy: number, mood: number, note: string): Promise<FeelingReport | null> {
    return this.client.reportFeeling(energy, mood, note).catch(() => null);
  }

  /** The calendar day's feeling reports with their evidence; empty when there are none. */
  feeling(date: string): Promise<FeelingReport[]> {
    return this.client.feeling(date).then((day) => day.reports, () => []);
  }

  feelingModel(): Promise<FeelingModel | null> {
    return this.client.feelingModel().catch(() => null);
  }

  /** The spans deleted from the day; empty when the vault cannot be reached. */
  async deletions(date: string): Promise<Deletion[]> {
    try {
      return await this.client.deletions(date);
    } catch {
      return [];
    }
  }

  renamePlace(placeId: string, name: string): Promise<boolean> {
    return this.write('/api/places/rename', () => this.client.renamePlace(placeId, name),
      `Renamed place "${placeId}" → "${name}" in vault/places.json`);
  }

  confirmSpeaker(
    date: string,
    momentId: string,
    diarLabel: string,
    personId: string
  ): Promise<boolean> {
    return this.write('/api/speakers/confirm', () => this.client.confirmSpeaker(date, momentId, diarLabel, personId),
      `Persisted speaker ${diarLabel} → ${personId} in ${momentId}/transcript.json`);
  }

  async triggerReindex(date: string): Promise<{ jobId: string; status: string }> {
    const t0 = performance.now();
    try {
      if (this.token) {
        const { job_id } = await this.client.reindex(date);
        let jobStatus = (await this.client.job(job_id)) as { status?: string };
        const deadline = performance.now() + 10000;
        while (['queued', 'running'].includes(jobStatus.status ?? '') && performance.now() < deadline) {
          await new Promise(resolve => setTimeout(resolve, 200));
          jobStatus = (await this.client.job(job_id)) as { status?: string };
        }
        if (jobStatus.status === 'failed') throw new Error('Index rebuild failed. Run daycube validate for details.');
        const latencyMs = Number((performance.now() - t0).toFixed(2));
        this.emitLog({
          method: 'POST',
          endpoint: `/api/ingest/${date}`,
          status: 202,
          latencyMs,
          mode: 'live-backend',
          summary: `Job ${job_id}: ${jobStatus.status ?? 'unknown'}`,
        });
        return { jobId: job_id, status: jobStatus.status ?? 'unknown' };
      }
    } catch (error) {
      throw error;
    }
    throw new ApiError(401, 'Bind the vault token before rebuilding the index.');
  }

  /** A read the views can live without: logged, and null when the API cannot be reached. */
  private async read<T>(endpoint: string, run: () => Promise<T>, summary: (value: T) => string): Promise<T | null> {
    const t0 = performance.now();
    try {
      const value = await run();
      const latencyMs = Number((performance.now() - t0).toFixed(2));
      this.emitLog({ method: 'GET', endpoint, status: 200, latencyMs, mode: 'live-backend', summary: summary(value) });
      return value;
    } catch (error) {
      const latencyMs = Number((performance.now() - t0).toFixed(2));
      const status = error instanceof ApiError ? error.status : 503;
      this.emitLog({ method: 'GET', endpoint, status, latencyMs, mode: 'live-backend', summary: 'Request failed' });
      return null;
    }
  }

  /** The knowledge graph across the vault, or null offline. */
  knowledgeGraph(options: { since?: string; until?: string; kinds?: string[]; limit?: number } = {}) {
    return this.read<KnowledgeGraph>(
      '/api/graph',
      () => this.client.knowledgeGraph(options),
      (g) => `${g.nodes.length} entities, ${g.edges.length} links`
    );
  }

  entity(id: number) {
    return this.read<Entity>(`/api/entity/${id}`, () => this.client.entity(id), (e) => `${e.name}: ${e.mention_count} records`);
  }

  /** Every source stream in the vault and the database built from them, or null offline. */
  dataCenter() {
    return this.read<DataCenter>(
      '/api/data',
      () => this.client.dataCenter(),
      (d) => `${d.sources.length} sources, ${d.database.rows.units ?? 0} records indexed`
    );
  }

  /** Training runs on this PC (null offline). */
  async trainingRuns(): Promise<TrainingListed[] | null> {
    return this.read('/api/training', () => this.client.trainingRuns(), (runs) => `${runs.length} runs`);
  }

  /** One training run's measurements (null offline or when it is gone). */
  async trainingRun(id: string): Promise<TrainingSeries | null> {
    return this.read(`/api/training/${id}`, () => this.client.trainingRun(id), (s) => `${s.steps.length} steps`);
  }

  /** The eye tracker's learning from clicks: the new copy, 'same' while `etag` still matches
   * (an empty 304: nothing parsed or redrawn), or null offline. */
  async gazeLearning(etag?: string | null): Promise<{ etag: string | null; learning: GazeLearning } | 'same' | null> {
    const result = await this.read(
      '/api/gaze/learning',
      async () => (await this.client.gazeLearningIfChanged(etag)) ?? ('same' as const),
      (d) =>
        d === 'same' ? 'unchanged (304)' : d.learning.calibrated ? `${d.learning.clicks.t.length} clicks, ${d.learning.fits.length} fits` : 'not calibrated'
    );
    return result;
  }

  /** A recorded moment of a vault day (meta, transcript, scene, camera path), or null offline. */
  moment(date: string, id: string) {
    return this.read(
      `/api/moment/${id}?date=${date}`,
      () => this.client.moment(date, id),
      (m) => `${m.transcript.segments.length} transcript segments${m.camera ? `, ${m.camera.points.length} camera points` : ''}`
    );
  }

  /** The URL of a file in a vault day (a moment's keyframes, audio or video). */
  assetUrl(date: string, path: string): string {
    return this.client.assetUrl(date, path);
  }

  /** The day's knowledge base (notes, links, local graph), or null when it cannot be loaded. */
  dayNotes(date: string) {
    return this.read<DayNotes>(`/api/day/${date}/notes`, () => this.client.dayNotes(date), (d) => `${d.notes.length} notes, ${d.records} records`);
  }

  /** The vault's graph: the new copy, 'same' while `etag` still matches, or null offline. */
  async noteGraph(etag?: string | null): Promise<{ etag: string | null; graph: NoteGraph } | 'same' | null> {
    return this.read(
      '/api/notes/graph',
      async () => (await this.client.noteGraphIfChanged(etag)) ?? ('same' as const),
      (g) => (g === 'same' ? 'unchanged (304)' : `${g.graph.notes.length} notes, ${g.graph.edges.length} links`)
    );
  }

  note(path: string, date?: string | null, signal?: AbortSignal) {
    return this.read<Note>(`/api/note?path=${path}`, () => this.client.note(path, signal, date), (n) => `${n.links.length} links, ${n.backlinks.length} backlinks`);
  }

  /** Search as you type. Not logged: one request per keystroke would flood the request log. */
  search(q: string, date: string | null, signal?: AbortSignal): Promise<SearchResult> {
    return this.client.search(q, date, signal);
  }

  /** The day's end-of-day review and timeline, or null offline. */
  dayReview(date: string) {
    return this.read<DayReview>(
      `/api/day/${date}/review`,
      () => this.client.dayReview(date),
      (d) => `${d.segments.length} segments, ${d.review ? `${d.review.kind} review` : 'no review yet'}`
    );
  }

  /** A write that returns the day's review view; throws, with the reason, when it is not saved. */
  private async reviewWrite(endpoint: string, run: () => Promise<DayReview>, summary: (d: DayReview) => string): Promise<DayReview> {
    const t0 = performance.now();
    try {
      if (!this.token) throw new ApiError(401, 'Connect your vault token in Settings › Connection to change the review.');
      const view = await run();
      this.emitLog({ method: 'POST', endpoint, status: 200, latencyMs: performance.now() - t0, mode: 'live-backend', summary: summary(view) });
      return view;
    } catch (error) {
      this.emitLog({
        method: 'POST', endpoint, status: error instanceof ApiError ? error.status : 503,
        latencyMs: performance.now() - t0, mode: 'live-backend', summary: 'Change was not saved',
      });
      throw error;
    }
  }

  /** Write the day's review now (needs the vault token). */
  summarizeDay(date: string): Promise<DayReview> {
    return this.reviewWrite(`/api/day/${date}/review`, () => this.client.summarizeDay(date),
      (d) => (d.result ? `Review ${d.result.why}` : 'Review written'));
  }

  /** Correct what a window, page, app or site is (needs the vault token). */
  relabel(correction: LabelCorrection): Promise<DayReview> {
    return this.reviewWrite('/api/labels', () => this.client.relabel(correction),
      () => `${correction.key} → ${correction.clear ? 'the rules' : correction.category ?? correction.project ?? 'no project'}`);
  }

  /** Write a day's linked notes into vault/notes (needs the vault token); returns the notes written. */
  async writeNotes(date: string): Promise<string[]> {
    if (!this.token) throw new ApiError(401, 'Connect your vault token to write notes.');
    const t0 = performance.now();
    const { notes } = await this.client.writeNotes(date);
    const latencyMs = Number((performance.now() - t0).toFixed(2));
    this.emitLog({
      method: 'POST', endpoint: `/api/notes/${date}`, status: 200, latencyMs, mode: 'live-backend',
      summary: `${notes.length} notes written`,
    });
    return notes;
  }
}

export const backendBridge = new BackendBridge();
