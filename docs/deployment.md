# Standalone explorer: deployment feasibility

Historical Phase 1 feasibility assessment. GitHub Pages deployment has since been removed from the roadmap; this document is retained for provenance, not as a planned phase.

The existing explorer is suitable for a static GitHub Pages demo in a later phase. Python performs the simulation, filtering, smoothing, and metric calculations before export; the browser displays those saved results. No server-side Python or new application framework is needed.

This phase investigates feasibility only. No Pages configuration, deployment workflow, repository settings, or remote settings were changed. The large standalone HTML was generated outside the repository and is not included in the Phase 1 files.

## Verified export and size

After running the notebook, its existing export function writes the current explorer, metrics, and settings:

```python
lab['export']('/tmp/kalman-exports')
```

The destination contains `kalman_explorer.html`, `kalman_metrics.csv`, and `kalman_settings.json`. Choose another local directory as appropriate. The freshly reproduced default HTML is **10,442,337 bytes (10.44 MB; 9.96 MiB)**; the value and environment are recorded in [reproduction.json](results/reproduction.json).

The HTML embeds its CSS, JavaScript, system-font declarations, recorded data, and compressed numerical arrays. Source inspection found no external scripts, stylesheets, fonts, images, or network-data requests. Its use of `Response` decodes in-memory streams; it does not fetch a remote resource. The standalone file can be opened directly in a compatible browser without a Python backend.

## What the public demo would show

The default export contains **Singer estimates for 30 seeds and two scenarios**, with four sensor-fusion methods: position only, velocity only, ordinary fusion, and gated fusion. Its 60 recorded cases include 480 method/mode metric records covering causal filtering and offline smoothing.

The browser's “30-seed results” tab compares these **fusion methods for the exported motion model**. It is distinct from the notebook's CV-WNA versus Singer comparison. There is no browser motion-model or arbitrary parameter control; changing the model, noise settings, or experiment configuration requires editing `CONFIG` and rerunning Python.

Available controls select the scenario, seed, filtering or offline smoothing, phase region, phase gallery and zoom, measurement visibility, uncertainty history, and simulator fault labels. Movie controls select an estimator and route region, step or scrub through saved timestamps, play/pause, change speed, and loop. These controls explore precomputed recordings; they do not rerun the estimator.

## Browser and hosting considerations

- The compressed export requires JavaScript, canvas, and native `DecompressionStream('gzip')`. This API has broad browser support, but older browsers may fail. The existing `build_dashboard(payload, compress=False)` option avoids native decompression at the cost of a larger export. See [MDN's compatibility information](https://developer.mozilla.org/en-US/docs/Web/API/DecompressionStream).
- The whole HTML and data index load initially. Individual runs and shared arrays decode on selection; the implementation caches up to eight runs and 128 decoded arrays. The roughly 10 MB download, parsing, decompression, and canvas rendering warrant cold-load and memory tests on phones and slower devices. No cross-platform performance budget has been established.
- The layout includes a narrow-screen breakpoint. Desktop inspection alone cannot establish mobile usability or compatibility across Chromium, Firefox, and Safari.
- GitHub documents a 1 GB published-site limit, a soft 100 GB monthly bandwidth limit, and a 10-minute deployment timeout. The export fits the size limit; repeated downloads still consume bandwidth. See [GitHub Pages limits](https://docs.github.com/en/pages/getting-started-with-github-pages/github-pages-limits).

Hosting behavior, deployed response headers, transfer compression, caching, and cross-platform performance remain unverified because no site was deployed.

## Minimal next-phase approach

After Phase 1 review, generate the existing default explorer reproducibly into a temporary build directory, copy it to `index.html`, and publish only that static directory through a GitHub Pages artifact workflow. This keeps large generated HTML out of source history. Use the standard `configure-pages`, `upload-pages-artifact`, and `deploy-pages` actions, following [GitHub's custom workflow documentation](https://docs.github.com/en/pages/getting-started-with-github-pages/using-custom-workflows-with-github-pages).

A branch-based static deployment is also possible, with `.nojekyll` in the publishing root to bypass Jekyll processing. A direct artifact workflow does not require that file or a Jekyll build. The artifact approach is preferable here because it avoids committing each generated export. See [GitHub's publishing-source guidance](https://docs.github.com/en/pages/getting-started-with-github-pages/configuring-a-publishing-source-for-your-github-pages-site).

Before publishing, verify a clean export in current desktop browsers and on a phone, including initial loading, all tabs, seed/scenario changes, smoothing, and playback. Link the demo to the notebook and state clearly that it shows precomputed synthetic experiments. Deployment and any interface changes belong to the next reviewed phase.
