/**
 * 3D Polar Vortex — SSW Events Registry
 * =====================================
 * To add a new SSW winter or a missing variable (GHT / PV) to the gallery:
 *   1. Place your generated HTML animation inside the `events/` folder.
 *   2. Add a block at the bottom of `SSW_EVENTS` below (or add `ght` / `pv`
 *      to an existing winter). Order does NOT matter — the gallery sorts all
 *      winters automatically by Day 0 (newest first).
 *   3. Add your technical parameters in `CONTRIBUTORS.md`.
 *
 * You do NOT need to edit `index.html`.
 *
 * ── Minimal example (copy & paste at the bottom of SSW_EVENTS) ────────────
 *
 *   {
 *       year: '2020-2021',                  // Required · shown as "SSW 2020–2021"
 *       type: 'major',                      // Optional · 'major' (default) or 'minor'
 *       morphology: 'displacement',         // Optional · 'split', 'displacement', 'mixed', 'undetermined' (or omit)
 *       day0: '2021-01-05',                 // Required · onset date (YYYY-MM-DD)
 *       summary: 'Optional short physical note about the event.',
 *       contributor: { initials: 'XY', anchor: 'your-full-name' }, // Optional
 *       ght: {
 *           file: 'events/3d.ght.anom.animation.ssw.2020.2021.html',
 *           period: '2020-12-26 → 2021-01-25', // Optional
 *           step: '31d daily'                  // Optional
 *       },
 *       pv: {
 *           file: 'events/3d.pv.lait_scaling.ssw.2020.2021.html',
 *           period: '2020-12-30 → 2021-01-25', // Optional
 *           step: '53f 12h · 20/30/40 PVU'     // Optional
 *       }
 *   },
 *
 * Tips:
 * - String shorthand is also supported:
 *     ght: 'events/3d.ght.anom.animation.ssw.2020.2021.html'
 *     pv:  'events/3d.pv.lait_scaling.ssw.2020.2021.html'
 * - Adding PV (or GHT) to an existing winter created by someone else?
 *   Put `contributor: { initials: 'XY', anchor: 'your-full-name' }` directly
 *   inside the `pv` (or `ght`) object to credit that variable separately.
 * - See CONTRIBUTING.md for the complete guide.
 */

window.SSW_EVENTS = [
    {
        year: '2022-2023',
        type: 'major',
        morphology: 'mixed',
        day0: '2023-02-27',
        summary: 'Late-February major SSW with a 13-day zonal wind reversal peaking at −18.5 m/s (10 hPa, 60°N) following an initial mid-February warming pulse.',
        ght: {
            file: 'events/3d.ght.anom.animation.ssw.2022.2023.html',
            period: '2023-02-17 → 2023-03-19',
            step: '31d daily'
        },
        pv: {
            file: 'events/3d.pv.lait_scaling.ssw.2022.2023.html',
            period: '2023-02-21 → 2023-03-19',
            step: '53f 12h · 20/30/40 PVU'
        }
    },
    {
        year: '2018-2019',
        type: 'major',
        morphology: 'mixed',
        day0: '2019-01-01',
        summary: 'Early-January major stratospheric warming with rapid breakdown of the polar vortex at the turn of 2019 and downward anomaly coupling.',
        ght: {
            file: 'events/3d.ght.anom.animation.ssw.2018.2019.html',
            period: '2018-12-22 → 2019-01-21',
            step: '31d daily'
        },
        pv: {
            file: 'events/3d.pv.lait_scaling.ssw.2018.2019.html',
            period: '2018-12-26 → 2019-01-21',
            step: '53f 12h · 20/30/40 PVU'
        }
    },
    {
        year: '2016-2017',
        type: 'major',
        morphology: 'mixed',
        day0: '2017-01-27',
        summary: 'Late-January major polar vortex disruption tracked from ten days before wind reversal.',
        ght: {
            file: 'events/3d.ght.anom.animation.ssw.2016.2017.html',
            period: '2017-01-17 → 2017-02-16',
            step: '31d daily'
        },
        pv: {
            file: 'events/3d.pv.lait_scaling.ssw.2016.2017.html',
            period: '2017-01-21 → 2017-02-16',
            step: '53f 12h · 20/30/40 PVU'
        }
    },
    {
        year: '2012-2013',
        type: 'major',
        morphology: 'mixed',
        day0: '2013-01-11',
        summary: 'Mid-January major SSW featuring pronounced high-latitude geopotential height anomalies propagating from the upper stratosphere downward.',
        ght: {
            file: 'events/3d.ght.anom.animation.ssw.2012.2013.html',
            period: '2013-01-01 → 2013-01-31',
            step: '31d daily'
        },
        pv: {
            file: 'events/3d.pv.lait_scaling.ssw.2012.2013.html',
            period: '2013-01-05 → 2013-01-31',
            step: '53f 12h · 20/30/40 PVU'
        }
    },
    {
        year: '2011-2012',
        type: 'minor',
        morphology: 'mixed',
        day0: '2012-01-14',
        summary: 'Upper-stratospheric minor warming event detected via sustained zonal wind reversal at 1 hPa (60°N) without full 10 hPa reversal.',
        ght: {
            file: 'events/3d.ght.anom.animation.sswm.2011.2012.html',
            period: '2012-01-04 → 2012-02-03',
            step: '31d daily'
        },
        pv: {
            file: 'events/3d.pv.lait_scaling.sswm.2011.2012.html',
            period: '2012-01-08 → 2012-02-03',
            step: '53f 12h · 20/30/40 PVU'
        }
    },
    {
        year: '2008-2009',
        type: 'major',
        morphology: 'split',
        day0: '2009-01-24',
        summary: 'Clearest vortex-splitting major SSW.',
        ght: {
            file: 'events/3d.ght.anom.animation.ssw.2008.2009.html',
            period: '2009-01-14 → 2009-02-13',
            step: '31d daily'
        },
        pv: {
            file: 'events/3d.pv.lait_scaling.ssw.2008.2009.html',
            period: '2009-01-18 → 2009-02-13',
            step: '53f 12h · 20/30/40 PVU'
        }
    },
    // ↑ Append new SSW winters right here (order doesn't matter; sorted newest-first automatically).
];
