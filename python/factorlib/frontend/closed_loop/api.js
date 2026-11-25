/**
 * 统一 API 请求封装与 SSE / 轮询降级任务订阅 (closed_loop/api.js)
 */

import { store } from './state.js';

export function resolveApiBase() {
  if (typeof window !== 'undefined' && window.location && window.location.protocol === 'file:') {
    store.apiBase = 'http://127.0.0.1:8080';
  } else {
    store.apiBase = '';
  }
  return store.apiBase;
}

export function marketApiPath(market, suffix) {
  const m = market === 'futures' ? 'futures' : 'stocks';
  const s = String(suffix || '').replace(/^\/+/, '');
  return `/api/${m}/${s}`;
}

export function closedLoopApiPath(market, suffix) {
  const m = market === 'futures' ? 'futures' : 'stocks';
  const s = String(suffix || '').replace(/^\/+/, '');
  return `/api/${m}/closed-loop/${s}`;
}

export async function apiFetch(path, options) {
  const url = store.apiBase + path;
  const opts = Object.assign(
    { headers: { 'Content-Type': 'application/json' } },
    options || {}
  );
  const resp = await fetch(url, opts);
  const data = await resp.json().catch(() => ({}));
  if (!resp.ok) {
    throw new Error(data.error || data.detail || ('HTTP ' + resp.status));
  }
  return data;
}

/**
 * 订阅异步回测任务：优先使用 EventSource (/stream)，连接异常或不可用时无缝降级为 600ms 轮询。
 */
export function subscribeBacktestTask(market, taskId, handlers) {
  const { onProgress, onCompleted, onFailed } = handlers || {};
  let settled = false;
  let pollTimer = null;
  let eventSource = null;

  const cleanup = () => {
    if (pollTimer) {
      clearInterval(pollTimer);
      pollTimer = null;
    }
    if (eventSource) {
      try {
        eventSource.close();
      } catch (_) {
        // ignore close failure
      }
      eventSource = null;
    }
  };

  const handleSnap = (snap) => {
    if (!snap || settled) return;
    if (onProgress && snap.progress) {
      onProgress(snap);
    }
    if (snap.status === 'completed') {
      settled = true;
      cleanup();
      if (onCompleted) onCompleted(snap.result, snap);
    } else if (snap.status === 'failed') {
      settled = true;
      cleanup();
      if (onFailed) onFailed(new Error(snap.error || '后台回测任务执行失败'));
    }
  };

  const startPolling = () => {
    if (settled || pollTimer) return;
    const pollOnce = async () => {
      if (settled) return;
      try {
        const snap = await apiFetch(
          closedLoopApiPath(market, 'tasks/' + encodeURIComponent(taskId))
        );
        handleSnap(snap);
      } catch (err) {
        if (!settled) {
          settled = true;
          cleanup();
          if (onFailed) onFailed(err);
        }
      }
    };
    pollOnce();
    pollTimer = setInterval(pollOnce, 600);
  };

  if (typeof window !== 'undefined' && typeof window.EventSource === 'function') {
    try {
      const streamUrl =
        store.apiBase +
        closedLoopApiPath(market, 'tasks/' + encodeURIComponent(taskId) + '/stream');
      eventSource = new window.EventSource(streamUrl);
      eventSource.onmessage = (ev) => {
        try {
          const snap = JSON.parse(ev.data || '{}');
          handleSnap(snap);
        } catch (_) {
          // ignore malformed event chunk
        }
      };
      eventSource.onerror = () => {
        if (settled) return;
        if (eventSource) {
          try {
            eventSource.close();
          } catch (_) {
            // ignore
          }
          eventSource = null;
        }
        startPolling();
      };
      return cleanup;
    } catch (_) {
      // Fallback to polling
    }
  }

  startPolling();
  return cleanup;
}
