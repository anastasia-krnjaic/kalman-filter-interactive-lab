# Standalone explorer: historical deployment assessment

Historical Phase 1 feasibility assessment. GitHub Pages deployment has since been removed from the roadmap; this document is retained for provenance, not as a planned phase.

The original assessment found the existing explorer technically suitable for a static GitHub Pages demo. Python performs the simulation, filtering, smoothing, and metric calculations before export; the browser displays those saved results. No server-side Python or new application framework is needed.

That assessment investigated feasibility only. No Pages configuration, deployment workflow, repository settings, or remote settings were changed. The large standalone HTML was generated outside the repository and is not included in the Phase 1 files.

## Verified export and size

After running the notebook, its existing export function writes the current explorer, metrics, and settings:

```python
lab['export']('/tmp/kalman-exports')
```

The destination contains `kalman_explorer.html`, `kalman_metrics.csv`, and `kalman_settings.json`. Choose another local directory as appropriate. The freshly reproduced default HTML is **10,442,337 bytes (10.44 MB; 9.96 MiB)**; the value and environment are recorded in [reproduction.json](results/reproduction.json).

The HTML embeds its CSS, JavaScript, system-font declarations, recorded data, and compressed numerical arrays. Source inspection found no external scripts, stylesheets, fonts, images, or network-data requests. Its use of `Response` decodes in-memory streams; it does not fetch a remote resource. The standalone file can be opened directly in a compatible browser without a Python backend.

## Exported explorer content

The default export contains **Singer estimates for 30 seeds and two scenarios**, with four sensor-fusion methods: position only, velocity only, ordinary fusion, and gated fusion. Its 60 recorded cases include 480 method/mode metric records covering causal filtering and offline smoothing.

The browser's “30-seed results” tab compares these **fusion methods for the exported motion model**. It is distinct from the notebook's CV-WNA versus Singer comparison. There is no browser motion-model or arbitrary parameter control; changing the model, noise settings, or experiment configuration requires editing `CONFIG` and rerunning Python.

Available controls select the scenario, seed, filtering or offline smoothing, phase region, phase gallery and zoom, measurement visibility, uncertainty history, and simulator fault labels. Movie controls select an estimator and route region, step or scrub through saved timestamps, play/pause, change speed, and loop. These controls explore precomputed recordings; they do not rerun the estimator.

## Browser and hosting considerations

- The compressed export requires JavaScript, canvas, and native `DecompressionStream('gzip')`. This API has broad browser support, but older browsers may fail. The existing `build_dashboard(payload, compress=False)` option avoids native decompression at the cost of a larger export. See [MDN's compatibility information](https://developer.mozilla.org/en-US/docs/Web/API/DecompressionStream).
- The whole HTML and data index load initially. Individual runs and shared arrays decode on selection; the implementation caches up to eight runs and 128 decoded arrays. The roughly 10 MB download, parsing, decompression, and canvas rendering warrant cold-load and memory tests on phones and slower devices. No cross-platform performance budget has been established.
- The layout includes a narrow-screen breakpoint. Desktop inspection alone cannot establish mobile usability or compatibility across Chromium, Firefox, and Safari.
- GitHub documents a 1 GB published-site limit, a soft 100 GB monthly bandwidth limit, and a 10-minute deployment timeout. The export fits the size limit; repeated downloads still consume bandwidth. See [GitHub Pages limits](https://docs.github.com/en/pages/getting-started-with-github-pages/github-pages-limits).

Hosting behavior, deployed response headers, transfer compression, caching, and cross-platform performance remain unverified because no site was deployed.

## Historical deployment proposal — not an active plan

The original proposal was to generate the default explorer reproducibly into a temporary build directory, copy it to `index.html`, and publish only that static directory through a GitHub Pages artifact workflow. The intent was to keep large generated HTML out of source history. It identified the standard `configure-pages`, `upload-pages-artifact`, and `deploy-pages` actions, following [GitHub's custom workflow documentation](https://docs.github.com/en/pages/getting-started-with-github-pages/using-custom-workflows-with-github-pages).

The assessment also considered a branch-based static deployment with `.nojekyll` in the publishing root. It preferred an artifact workflow, which would avoid a Jekyll build and committing each generated export. See [GitHub's publishing-source guidance](https://docs.github.com/en/pages/getting-started-with-github-pages/configuring-a-publishing-source-for-your-github-pages-site).

The proposal called for desktop and phone checks of loading, tabs, seed/scenario changes, smoothing, and playback before any publication, with clear labeling of precomputed synthetic estimates. It was not implemented. Deployment was removed from the roadmap; no deployment or interface work is planned.
