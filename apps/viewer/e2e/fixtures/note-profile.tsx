import React, { Profiler, useState } from 'react';
import { createRoot } from 'react-dom/client';
import { NotePanel } from '../../src/components/knowledge/NotePanel';
import '../../src/styles/app.css';

const empty = new Set<string>();
const open = () => undefined;
const kindOf = () => 'note' as const;
const dailies: string[] = [];
const times: number[] = [];
(window as any).noteProfile = { times };

function Profile() {
  const [query, setQuery] = useState('');
  return <Profiler id="note-parent" onRender={(_, phase, duration) => { if (phase === 'update') times.push(duration); }}>
    <div className="kb" data-panel="true" style={{ height: '100vh' }}>
      <input aria-label="Benchmark search" value={query} onChange={(e) => setQuery(e.target.value)} />
      <div style={{ width: 460, height: 800 }}>
        <NotePanel path="Load fixture.md" dailies={dailies} recordedDays={empty} placesDays={empty}
          kindOf={kindOf} onOpen={open} onOpenDay3d={() => undefined} onClose={() => undefined} />
      </div>
    </div>
  </Profiler>;
}
createRoot(document.getElementById('root')!).render(<Profile />);
