/* ========================================
   Plotly chart render functions
   ======================================== */

function chartLayout(opts) {
    opts = opts || {};
    var layout = {
        paper_bgcolor: '#ffffff',
        plot_bgcolor: '#ffffff',
        font: { family: 'system-ui, sans-serif', size: 11, color: '#1a1a1a' },
        margin: { l: 50, r: 20, t: 10, b: 40 },
        xaxis: {
            gridcolor: '#e5e5e5',
            zerolinecolor: '#cccccc',
            tickfont: { color: '#1a1a1a' },
            title: { font: { color: '#1a1a1a', size: 12 } }
        },
        yaxis: {
            gridcolor: '#e5e5e5',
            zerolinecolor: '#cccccc',
            tickfont: { color: '#1a1a1a' },
            title: { font: { color: '#1a1a1a', size: 12 } }
        },
        hovermode: 'x unified',
        showlegend: !!opts.showLegend
    };
    if (opts.showLegend) {
        layout.legend = { font: { color: '#1a1a1a' }, orientation: 'h', y: 1.02 };
    }
    if (opts.height) {
        layout.height = opts.height;
    }
    return layout;
}

var plotlyConfig = { responsive: true, displayModeBar: false };

/* --- Analysis charts ------------------------------------------------ */

function renderNormalizedPrices(elId, data) {
    var traces = [
        {
            x: data.a.dates, y: data.a.values,
            name: data.ticker_a,
            line: { color: '#2196f3', width: 1.5 },
            type: 'scatter'
        },
        {
            x: data.b.dates, y: data.b.values,
            name: data.ticker_b,
            line: { color: '#ff9800', width: 1.5 },
            type: 'scatter'
        }
    ];
    var layout = chartLayout({ showLegend: true, height: 280 });
    layout.yaxis.title = { text: 'Indexed Price', font: { color: '#1a1a1a', size: 12 } };
    Plotly.newPlot(elId, traces, layout, plotlyConfig);
}

function renderZScore(elId, data) {
    var traces = [
        {
            x: data.dates, y: data.values,
            name: 'Z-Score',
            line: { color: '#2196f3', width: 1.5 },
            fill: 'tozeroy',
            fillcolor: 'rgba(33,150,243,0.1)',
            type: 'scatter'
        }
    ];
    var layout = chartLayout({ height: 280 });
    layout.yaxis.title = { text: 'Z-Score', font: { color: '#1a1a1a', size: 12 } };
    layout.yaxis.range = [-5, 5];
    layout.shapes = [
        { type: 'line', y0: data.entry_threshold, y1: data.entry_threshold, x0: 0, x1: 1, xref: 'paper', line: { dash: 'dash', color: '#f44336', width: 1 } },
        { type: 'line', y0: -data.entry_threshold, y1: -data.entry_threshold, x0: 0, x1: 1, xref: 'paper', line: { dash: 'dash', color: '#4caf50', width: 1 } },
        { type: 'line', y0: 0, y1: 0, x0: 0, x1: 1, xref: 'paper', line: { dash: 'dot', color: '#999', width: 1 } }
    ];
    Plotly.newPlot(elId, traces, layout, plotlyConfig);
}

function renderSpreadSignals(elId, data) {
    var traces = [
        {
            x: data.spread.dates, y: data.spread.values,
            name: 'Spread',
            line: { color: '#2196f3', width: 1.5 },
            type: 'scatter'
        },
        {
            x: data.mean.dates, y: data.mean.values,
            name: 'Mean',
            line: { color: '#999', width: 1, dash: 'dot' },
            type: 'scatter'
        }
    ];

    if (data.longs.dates.length > 0) {
        traces.push({
            x: data.longs.dates, y: data.longs.values,
            mode: 'markers', name: 'Long',
            marker: { symbol: 'triangle-up', size: 10, color: '#4caf50' },
            type: 'scatter'
        });
    }
    if (data.shorts.dates.length > 0) {
        traces.push({
            x: data.shorts.dates, y: data.shorts.values,
            mode: 'markers', name: 'Short',
            marker: { symbol: 'triangle-down', size: 10, color: '#f44336' },
            type: 'scatter'
        });
    }
    if (data.exits.dates.length > 0) {
        traces.push({
            x: data.exits.dates, y: data.exits.values,
            mode: 'markers', name: 'Exit',
            marker: { symbol: 'circle', size: 6, color: '#999' },
            type: 'scatter'
        });
    }

    var layout = chartLayout({ showLegend: true, height: 320 });
    layout.yaxis.title = { text: 'Spread', font: { color: '#1a1a1a', size: 12 } };
    Plotly.newPlot(elId, traces, layout, plotlyConfig);
}

/* --- Backtest charts ------------------------------------------------ */

function renderEquityCurve(elId, data) {
    var traces = [
        {
            x: data.dates, y: data.values,
            name: 'Equity',
            line: { color: '#2196f3', width: 1.5 },
            fill: 'tozeroy',
            fillcolor: 'rgba(33,150,243,0.1)',
            type: 'scatter'
        }
    ];
    var layout = chartLayout({ height: 320 });
    layout.yaxis.title = { text: 'Equity ($)', font: { color: '#1a1a1a', size: 12 } };
    Plotly.newPlot(elId, traces, layout, plotlyConfig);
}

function renderRollingSharpe(elId, data) {
    var traces = [
        {
            x: data.dates, y: data.values,
            name: 'Rolling Sharpe',
            line: { color: '#2196f3', width: 1.5 },
            type: 'scatter'
        }
    ];
    var layout = chartLayout({ height: 240 });
    layout.yaxis.title = { text: 'Sharpe (252d)', font: { color: '#1a1a1a', size: 12 } };
    layout.shapes = [
        { type: 'line', y0: 0, y1: 0, x0: 0, x1: 1, xref: 'paper', line: { dash: 'dot', color: '#999', width: 1 } },
        { type: 'line', y0: 1, y1: 1, x0: 0, x1: 1, xref: 'paper', line: { dash: 'dash', color: '#4caf50', width: 1 } }
    ];
    Plotly.newPlot(elId, traces, layout, plotlyConfig);
}

function renderReturnsDistribution(elId, data) {
    var traces = [
        {
            x: data,
            nbinsx: 15,
            marker: { color: '#2196f3', opacity: 0.7 },
            type: 'histogram'
        }
    ];
    var layout = chartLayout({ height: 320 });
    layout.xaxis.title = { text: 'Return (%)', font: { color: '#1a1a1a', size: 12 } };
    layout.yaxis.title = { text: 'Count', font: { color: '#1a1a1a', size: 12 } };
    layout.shapes = [
        { type: 'line', x0: 0, x1: 0, y0: 0, y1: 1, yref: 'paper', line: { dash: 'dash', color: '#999' } }
    ];
    Plotly.newPlot(elId, traces, layout, plotlyConfig);
}

/* --- Health charts -------------------------------------------------- */

function renderRollingPValue(elId, data) {
    var traces = [
        {
            x: data.dates, y: data.values,
            line: { color: '#2196f3', width: 1.5 },
            fill: 'tozeroy',
            fillcolor: 'rgba(33,150,243,0.1)',
            type: 'scatter'
        }
    ];
    var layout = chartLayout({ height: 280 });
    layout.yaxis.title = { text: 'P-Value', font: { color: '#1a1a1a', size: 12 } };
    var yMax = Math.max(0.2, (data.max_val || 0.2) * 1.1);
    layout.yaxis.range = [0, yMax];
    layout.shapes = [
        { type: 'rect', y0: 0.10, y1: yMax, x0: 0, x1: 1, xref: 'paper', fillcolor: 'rgba(244,67,54,0.05)', line: { width: 0 } },
        { type: 'line', y0: 0.05, y1: 0.05, x0: 0, x1: 1, xref: 'paper', line: { dash: 'dash', color: '#4caf50', width: 1 } },
        { type: 'line', y0: 0.10, y1: 0.10, x0: 0, x1: 1, xref: 'paper', line: { dash: 'dash', color: '#ff9800', width: 1 } }
    ];
    Plotly.newPlot(elId, traces, layout, plotlyConfig);
}

function renderRollingHalfLife(elId, data) {
    var traces = [
        {
            x: data.dates, y: data.values,
            line: { color: '#2196f3', width: 1.5 },
            fill: 'tozeroy',
            fillcolor: 'rgba(33,150,243,0.1)',
            type: 'scatter'
        }
    ];
    var layout = chartLayout({ height: 280 });
    layout.yaxis.title = { text: 'Days', font: { color: '#1a1a1a', size: 12 } };
    layout.shapes = [
        { type: 'line', y0: 1, y1: 1, x0: 0, x1: 1, xref: 'paper', line: { dash: 'dash', color: '#ff9800', width: 1 } },
        { type: 'line', y0: 30, y1: 30, x0: 0, x1: 1, xref: 'paper', line: { dash: 'dash', color: '#ff9800', width: 1 } }
    ];
    Plotly.newPlot(elId, traces, layout, plotlyConfig);
}

function renderEquityCurveSplit(elId, data, splitDate) {
    var traces = [
        {
            x: data.dates, y: data.values,
            name: 'Equity',
            line: { color: '#2196f3', width: 1.5 },
            fill: 'tozeroy',
            fillcolor: 'rgba(33,150,243,0.1)',
            type: 'scatter'
        }
    ];
    var layout = chartLayout({ height: 320 });
    layout.yaxis.title = { text: 'Equity ($)', font: { color: '#1a1a1a', size: 12 } };
    layout.shapes = [
        {
            type: 'line',
            x0: splitDate, x1: splitDate,
            y0: 0, y1: 1,
            yref: 'paper',
            line: { dash: 'dash', color: '#f44336', width: 2 }
        }
    ];
    layout.annotations = [
        {
            x: splitDate, y: 1, yref: 'paper',
            text: 'Train | Test',
            showarrow: false,
            font: { size: 11, color: '#f44336' },
            yanchor: 'bottom'
        }
    ];
    Plotly.newPlot(elId, traces, layout, plotlyConfig);
}

function renderRollingHedgeRatio(elId, data) {
    var traces = [
        {
            x: data.dates, y: data.values,
            line: { color: '#2196f3', width: 1.5 },
            fill: 'tozeroy',
            fillcolor: 'rgba(33,150,243,0.1)',
            type: 'scatter'
        }
    ];
    var layout = chartLayout({ height: 220 });
    layout.yaxis.title = { text: 'Hedge Ratio', font: { color: '#1a1a1a', size: 12 } };
    Plotly.newPlot(elId, traces, layout, plotlyConfig);
}
