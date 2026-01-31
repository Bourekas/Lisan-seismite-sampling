import os
import math
import pandas as pd
import numpy as np 
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from scipy.signal import resample
from scipy.interpolate import interp1d
from collections import defaultdict
from scipy.stats import sem
from scipy.stats import linregress
from scipy.optimize import curve_fit

def table_to_directory(filepath):

    """
    Converts a table in CSV format into a structured directory format.
    Additionally, extracts the geographical coordinates of the outcrop if available.
    
    Returns a list of layer‐dicts, each containing a "coordinates" key (same for all layers).
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Error: The file '{filepath}' does not exist!")
    
    df = pd.read_csv(filepath, dtype=str)
    outcrop_directory = []
    section = None

        # Extract the outcrop number (if any)
    outcrop_number = None
    if "Outcrop number" in df.columns:
        coord_series = df["Outcrop number"].dropna()
        if not coord_series.empty:
            raw = coord_series.iloc[0]
            outcrop_number = raw.strip() if isinstance(raw, str) else str(raw)

    # -------------- Extract the coordinate string (if any) --------------
    coordinates = None
    if "Coordinates" in df.columns:
        coord_series = df["Coordinates"].dropna()
        if not coord_series.empty:
            coordinates = coord_series.iloc[0].strip()
    # ---------------------------------------------------------------------

    for index, row in df.iterrows():
        # Detect a “Section number: …” header row
        if isinstance(row[0], str) and "Section number" in row[0]:
            section = row[0]
            continue

        # Parse thickness (cm → m)
        try:
            thickness = float(row[0]) * 1e-2
        except ValueError:
            continue

        # Parse vorticity from column index 4 (if present)
        try:
            vorticity = float(row[4]) if row[4] is not None else None
        except (ValueError, IndexError):
            vorticity = None

        # Identify layer type
        if "Gypsum" in str(row[1]):
            name, color, hatch = "Gypsum", "darkgoldenrod", "--"
        elif "Conglomerate" in str(row[1]):
            name, color, hatch = "Conglomerate", "lightgray", ".."
        elif "L" in str(row[1]):
            name, color, hatch = "Aragonite-detritus varves", "darkkhaki", "--"
        elif "S." in str(row[1]) or "SA" in str(row[1]):
            name, color, hatch = "Deformation layer", "palegoldenrod", "//"
        else:
            continue

        outcrop_directory.append({
            "section": section,
            "name": name,
            "thickness": thickness,
            "vorticity": vorticity,
            "color": color,
            "hatch": hatch,
            "coordinates": coordinates,   # same string for every layer
            "outcrop_number": outcrop_number
        })
    
    return outcrop_directory

def outplot(layers, outcrop_title, fig_dir):
    """
    Plot a 1.8"×10" stratigraphic column with:
      - y‐axis ticks fully visible on the left
      - legend omitted here (we just draw the column)
      - no clipping of ticks or title

    We use a single Axes to draw the column; the legend step is commented out.
    """
    # Compute cumulative thickness
    cum_th = [0]
    for layer in layers:
        cum_th.append(cum_th[-1] + layer["thickness"])

    # Create figure
    fig = plt.figure(figsize=(1.8, 10))
    gs = fig.add_gridspec(
        nrows=1, ncols=2,
        width_ratios=[3, 1],
        left=0.20, right=0.95, top=0.97, bottom=0.03,
        wspace=0.02
    )
    ax_col = fig.add_subplot(gs[0, 0])

    # Draw each layer
    for i, layer in enumerate(layers):
        ax_col.add_patch(
            plt.Rectangle(
                (0, cum_th[i]),
                1,
                layer["thickness"],
                facecolor=layer["color"],
                edgecolor="black",
                hatch=layer["hatch"]
            )
        )

    # Formatting
    ax_col.set_xlim(0, 1)
    ax_col.set_ylim(0, cum_th[-1])
    ax_col.set_xticks([])
    ax_col.set_ylabel("Elevation (m)", fontsize=10)
    ax_col.set_title(outcrop_title, fontsize=12)
    ax_col.yaxis.tick_left()
    ax_col.tick_params(axis="y", labelsize=8)

    # Build legend handles (if you ever want to place them)
    handles = []
    seen = set()
    for layer in layers:
        if layer["name"] not in seen:
            seen.add(layer["name"])
            handles.append(
                Patch(
                    facecolor=layer["color"],
                    edgecolor="black",
                    label=layer["name"],
                    hatch=layer["hatch"]
                )
            )
    # If you want a legend in its own Axes (uncomment below):
    # ax_legend = fig.add_subplot(gs[0, 1])
    # ax_legend.axis("off")
    # ax_legend.legend(handles=handles, title="Layers",
    #                  loc="center", fontsize=6, title_fontsize=7, frameon=False)

    # Save figure
    fig_name = f"outplot_{outcrop_title.replace(' ', '_')}.png"
    fig_path = os.path.join(fig_dir, fig_name)
    os.makedirs(fig_dir, exist_ok=True)
    fig.savefig(fig_path, dpi=300)
    plt.close(fig)
    print(f"Figure saved at: {fig_path}")

def outcrop_to_boxcar(outcrop, scale=1000):
    """
    Converts a vertical outcrop into a 1D boxcar array.
    """
    boxcar = []
    for layer in outcrop:
        n_steps = int(layer["thickness"] * scale)
        if layer["name"] == "Deformation layer":
            val = layer["vorticity"] if layer["vorticity"] is not None else 1
            boxcar.extend([val] * n_steps)
        else:
            boxcar.extend([0] * n_steps)
    return np.array(boxcar)

def normalized_cross_correlation(x, y):
    """
    Compute the maximum normalized cross-correlation between x, y,
    and return (max_corr, lag) where lag is the shift in samples
    that gives that max correlation.
    """
    x = np.array(x, dtype=float)
    y = np.array(y, dtype=float)

    # full (unnormalized) cross‐correlation
    corr = np.correlate(x - x.mean(), y - y.mean(), mode="full")

    # normalization factor
    denom = math.sqrt(((x - x.mean())**2).sum() * ((y - y.mean())**2).sum())
    if denom == 0:
        return 0.0, 0

    # normalized correlation array
    corr_norm = corr / denom

    # find the index of the maximum correlation
    max_idx = np.argmax(corr_norm)
    max_corr = corr_norm[max_idx]

    # compute lags: from -(len(y)-1) up to +(len(x)-1)
    lags = np.arange(-len(y) + 1, len(x))

    # the lag corresponding to that max correlation
    best_lag = lags[max_idx]

    return max_corr, best_lag

def convert_boxcar_to_time_aligned(layers, sedimentation_rate=0.00053, scale=1000):
    """
    Converts an outcrop's boxcar array to a time-domain array aligned such that:
    - The largest gypsum layer ends at time zero, if any remain after removing topmost gypsum.
    - Otherwise, the base of the outcrop is aligned to time zero.
    - Output is reversed in time (youngest at t=0).
    """

    # Step 1: Remove topmost gypsum layer if present
    if layers and layers[-1]["name"].lower() == "gypsum":
        layers = layers[:-1]

    # Step 2: Create spatial boxcar
    spatial_boxcar = outcrop_to_boxcar(layers, scale=scale)

    # Step 3: Compute time resolution
    time_resolution = 1 / (scale * sedimentation_rate)
    total_time = len(spatial_boxcar) * time_resolution

    # Step 4: Try to align using largest gypsum
    gypsum_layers = [layer for layer in layers if layer["name"].lower() == "gypsum"]
    if gypsum_layers:
        max_thickness = max(layer["thickness"] for layer in gypsum_layers)
        selected_layer = next(layer for layer in gypsum_layers if layer["thickness"] == max_thickness)
        gypsum_time = min(
            selected_layer["thickness"] / sedimentation_rate,
            sum(layer["thickness"] / sedimentation_rate for layer in layers)
        )
        gypsum_index = int(gypsum_time / time_resolution)
    else:
        gypsum_index = 0  # fallback: no gypsum left

    # Step 5: Shift so that gypsum ends (or base starts) at t=0
    shifted_deformation = np.zeros_like(spatial_boxcar)
    if gypsum_index < len(spatial_boxcar):
        shifted_deformation[:len(spatial_boxcar) - gypsum_index] = spatial_boxcar[gypsum_index:]

    # Step 6: Reverse time and deformation arrays
    reversed_deformation = np.flip(shifted_deformation)
    reversed_time = np.linspace(0, total_time, len(reversed_deformation))

    return {
        "time": reversed_time,
        "deformation": reversed_deformation
    }

save_dir = r"C:\Users\Parthonaax\Desktop\Lisan\ICDP-5017 figures"
data_dir = r"C:\Users\Parthonaax\Desktop\Lisan\outcrop data files"
core_fn  = "ICDP_5017_1__A_59_1-61_4-BGU-CGU - Sheet1.csv"
scale = 0.4477317554

# 1) make sure icdp_path is defined correctly:
icdp_path = os.path.join(data_dir, core_fn)

# 2) read *that* path with pandas:
df = pd.read_csv(icdp_path, skiprows=2, header=0, dtype=str)

# 2) Identify the columns by position
#    First data column = thickness (in mm)
#    Second data column = layer type
#    Fifth data column = vorticity
thickness_col = df.columns[0]
type_col      = df.columns[1]
vort_col      = df.columns[4] if len(df.columns) > 4 else None

# 3) Clean and convert thickness (mm → m)
df['thickness_m'] = pd.to_numeric(df[thickness_col], errors='coerce') * 1e-2
df = df[df['thickness_m'].notna()]
print(f'{df}')

# 4) Clean vorticity
if vort_col:
    df['vorticity'] = pd.to_numeric(df[vort_col], errors='coerce')
else:
    df['vorticity'] = np.nan

# 5) Map to boxcar values
def map_value(row):
    desc = str(row[type_col])
    if 'S.' in desc or 'SA' in desc:
        return row['vorticity'] if not np.isnan(row['vorticity']) else 1
    else:
        return 0

df['box_val'] = df.apply(map_value, axis=1)
total_thickness = df['thickness_m'].sum()
print(f"\n\n\n\n\Total thickness in df: {total_thickness:.2f} m\n\n\n\n")
# 6) Build the icdpbox array at 1000 steps per meter
scale = 1000  # samples per meter
parts = [
    np.full(int(m * scale), v) 
    for m, v in zip(df['thickness_m'], df['box_val'])
]


icdp_layers = []
for _, row in df.iterrows():
    desc       = str(row[type_col])
    thickness  = row['thickness_m']
    vort       = row['vorticity'] if not np.isnan(row['vorticity']) else None

    # map text → standardized layer names/colors/hatches
    if 'Gypsum' in desc:
        name, color, hatch = 'Gypsum', 'darkgoldenrod', '--'
    elif 'Conglomerate' in desc:
        name, color, hatch = 'Conglomerate', 'lightgray', '..'
    elif 'L' in desc:
        name, color, hatch = 'Aragonite-detritus varves', 'darkkhaki', '--'
    elif 'S.' in desc or 'SA' in desc:
        name, color, hatch = 'Deformation layer', 'palegoldenrod', '//'
    else:
        # skip any rows that aren’t one of the above
        continue

    icdp_layers.append({
        'section':       None,            # or pull from metadata if you need
        'name':          name,
        'thickness':     thickness,       # in meters
        'vorticity':     vort,
        'color':         color,
        'hatch':         hatch,
        'coordinates':   None,            # likewise, if you have coords
        'outcrop_number': None            # fill in if you want
    })

# Now 'layers' is exactly what your outplot() and outcrop_to_boxcar()
# expect. You can:
icdp_box = outcrop_to_boxcar(icdp_layers)    # box‐car array
outplot(icdp_layers, 'ICDP-5017', save_dir) # your strat column

icdpbox = np.concatenate(parts) if parts else np.array([])

# 7) Inspect results
print("Number of layers parsed:", len(df))
print("Total samples in icdpbox:", len(icdpbox))
print("Sample values:", np.unique(icdpbox[:20]))

original_length = sum(layer["thickness"] for layer in icdp_layers)
desired_length = 4.54
scale = desired_length / original_length
N       = len(icdp_box)
new_N   = int(N * scale) 
x_orig  = np.linspace(0, original_length, N)
x_target = np.linspace(0, desired_length, new_N)
x_target = np.linspace(0, 4.54, new_N)   # desired uniform grid over 0…4.54 m

#Build interpolator on the *compressed* abscissa
x_compressed = x_orig * scale
interp_func  = interp1d(
    x_compressed,
    icdp_box,
    kind='linear',
    fill_value='extrapolate'
)

#Resample your core trace onto the 4.54 m grid
icdp_resampled = interp_func(x_target)

compressed_layers = []
for lyr in icdp_layers:
    lyr2 = lyr.copy()
    lyr2["thickness"] = lyr2["thickness"] * scale
    compressed_layers.append(lyr2)

outplot(
    compressed_layers,
    f"ICDP-5017 (compressed × {scale:.3f})",
    save_dir
)

files = [fn for fn in os.listdir(data_dir) if fn.lower().endswith('.csv') and fn != core_fn] #list of all outcrops but the one of the icdp
print("\n\nCSV files found:\n", files)

#plot the cc of all outcrops with the icdp core
ccc = []
outcrop_nums = []
ccs          = []
for fn in files:
    path   = os.path.join(data_dir, fn)
    layers = table_to_directory(path)
    num = layers[0].get('outcrop_number')
    print(f"{fn!r} → raw outcrop_number: {num!r}")
    box    = outcrop_to_boxcar(layers)

    #pad traces
    lenbox = len(box)
    lencore = len(icdp_resampled)
    maxlen = max(lenbox, lencore)
    if lencore > lenbox:
        box = np.pad(box, np.zeros_like(lencore-lenbox))
    else:
        icdp_resampled = np.pad(icdp_resampled, np.zeros_like(lenbox - lencore))

    cc, _  = normalized_cross_correlation(icdp_resampled, box)
    outcrop_nums.append(num)
    ccs.append(cc)

print("\nNums:\n", outcrop_nums)
print("\nCCs: \n", ccs)

positions = list(range(len(outcrop_nums)))

plt.figure(figsize=(8,4))
plt.bar(positions, ccs, color='C0')

# Replace the x-ticks with your string labels
plt.xticks(positions, outcrop_nums, rotation=45, ha='right')

plt.xlabel('Outcrop number')
plt.ylabel('$max(|cc_{ij}(\delta t)|)$')
plt.title('ICDP-5017 Core vs. Other Outcrops')
plt.tight_layout()
plt.show()

plt.figure()
plt.plot(icdp_box)
plt.xlabel('Length (mm)')
plt.ylabel('DD')
plt.title('ICDP-5017-A-59-1 to 61-4 (BGU to CGU)')
plt.show()

plt.figure()
plt.plot(icdp_resampled)
plt.xlabel('Length (mm)')
plt.ylabel('DD')
plt.title('ICDP-5017-A-59-1 to 61-4 (BGU to CGU) compressed to onshore scale')
plt.show()


alloutcrops = []
for fn in os.listdir(data_dir):
    if not fn.lower().endswith('.csv'):
        continue
    path = os.path.join(data_dir, fn)
    if fn == core_fn:
        # use already-computed compressed_layers instead of re-reading
        layers = compressed_layers
        coord_str = next((lyr.get('coordinates') for lyr in icdp_layers if lyr.get('coordinates')), None)
    else:
        layers = table_to_directory(path)
        coord_str = next((lyr.get('coordinates') for lyr in layers if lyr.get('coordinates')), None)
    # Extract outcrop_number if present
    out_no = next((lyr.get('outcrop_number') for lyr in layers if lyr.get('outcrop_number')), None)
    alloutcrops.append({
        'filename': fn,
        'layers': layers,
        'coord_str': coord_str,
        'outcrop_number': out_no
    })

# --- Exclude any sites per user input ---
unwanted = input("List any filenames to exclude (comma-separated), or press Enter to keep all: ")
unwanted = {fn.strip() for fn in unwanted.split(',') if fn.strip()}
# filter alloutcrops
alloutcrops = [site for site in alloutcrops if site['filename'] not in unwanted]

# --- Include the core first if not excluded ---
if core_fn not in unwanted:
    # prepend or ensure core is in list
    core_entry = next((s for s in alloutcrops if s['filename']==core_fn), None)
    if core_entry:
        # move to front
        alloutcrops.remove(core_entry)
        alloutcrops.insert(0, core_entry)
    else:
        # create and insert
        layers = table_to_directory(icdp_path)
        coord_str = layers[0].get('coordinates') if layers else None
        alloutcrops.insert(0, {
            'filename': core_fn,
            'layers': layers,
            'coord_str': coord_str
        })

# --- Compute events per 1 kyr for each outcrop ---
sedimentation_rate_myr = 0.00053  # (m/yr)
window_size = 1000               # years

time_boxcar_dict = {}
event_bins_summary = {}
for site in alloutcrops:
    fname = site['filename']
    layers = site['layers']
    if not layers:
        continue
    # time-align
    data = convert_boxcar_to_time_aligned(layers, sedimentation_rate=sedimentation_rate_myr)
    t = data['time']
    deform = data['deformation']
    # bin events
    max_time = t.max()
    n_bins = int(max_time // window_size) + 1
    counts = []
    for b in range(n_bins):
        start, end = b*window_size, (b+1)*window_size
        seg = deform[(t>=start)&(t<end)]
        ev_cnt, in_event = 0, False
        for v in seg:
            if v!=0 and not in_event:
                ev_cnt += 1; in_event = True
            elif v==0:
                in_event = False
        counts.append(ev_cnt)
    event_bins_summary[fname] = counts

# compute mean & stderr
mean_events = {} ; stderr_events = {}
for fname, counts in event_bins_summary.items():
    arr = np.array(counts)
    if arr.size==0: continue
    μ = arr.mean()
    σ = arr.std(ddof=1) if arr.size>1 else 0.0
    se = σ/np.sqrt(arr.size)
    mean_events[fname] = μ
    stderr_events[fname] = se

labels = []
means  = []
ses    = []
for site in alloutcrops:
    fn = site['filename']
    if fn not in mean_events:
        continue
    # find first non-null outcrop_number from layers
    out_no = next((lyr.get('outcrop_number') for lyr in site['layers'] if lyr.get('outcrop_number')), None)
    label = out_no or fn.replace('.csv','')
    if label == 'ICDP_5017_1__A_59_1-61_4-BGU-CGU - Sheet1':
        label = 'ICDP 5017'
    labels.append(label)
    means.append(mean_events[fn])
    ses.append(stderr_events[fn])

overall_mean = np.mean(list(mean_events.values()))

x = np.arange(len(labels))
plt.figure(figsize=(10, 5))
plt.bar(x, means, yerr=ses, capsize=5, color='C2', edgecolor='black')
plt.axhline(overall_mean, color='gray', linestyle='--', linewidth=1,
            label=f'Overall mean: {overall_mean:.2f} ev/1kyr')
plt.xticks(x, labels, rotation=45, ha='right')
plt.ylabel('Mean events per 1000 yr')
plt.title('Mean Event Rates per Outcrop (± SE)')
plt.legend()
plt.tight_layout()

# Save and show
outpath = os.path.join(save_dir, 'mean_events_per_outcrop.png')
plt.savefig(outpath, dpi=300)
plt.show()
print(f"Saved mean‐events bar chart to: {outpath}")

# --- build alloutcrops here, including compressed core as before ---

sed_rate = 0.00053  # m/yr
event_times_all = []
event_times_by_dd = defaultdict(list)

for site in alloutcrops:
    layers = site['layers']
    data = convert_boxcar_to_time_aligned(layers, sedimentation_rate=sed_rate, scale=1000)
    t, d = data['time'], data['deformation']
    prev = 0
    for ti, val in zip(t, d):
        if val and not prev:
            event_times_all.append(ti)
            event_times_by_dd[int(val)].append(ti)
        prev = val

intervals_all = np.diff(sorted(event_times_all))
intervals_by_dd = {dd: np.diff(sorted(times)) 
                   for dd, times in event_times_by_dd.items() if len(times)>1}

def exp_pdf(x, lambd): return lambd*np.exp(-lambd*x)

# Overall
mean_all = intervals_all.mean(); std_all = intervals_all.std(ddof=1)
lambd_all = 1/mean_all; n_events = len(event_times_all)
plt.figure(figsize=(6,4))
plt.hist(intervals_all, bins=300, density=True, color='seagreen', alpha=0.6,
         label=f'N events={n_events}\nMean={mean_all:.1f}±{std_all:.1f} yr')
xs = np.linspace(0, intervals_all.max(), 200)
plt.plot(xs, exp_pdf(xs,lambd_all), 'darkgreen', lw=2,
         label=f'f(x)={lambd_all:.3f}e^(-{lambd_all:.3f}x)')
plt.legend(); plt.title('Recurrence-Time PDF for All Seismites')
plt.xlabel('Recurrence time (yr)'); plt.ylabel('probability')
plt.tight_layout(); plt.show()

# By degree
fig, axs = plt.subplots(2,2,figsize=(8,6), sharex=True, sharey=True)

# mapping from DD → full text
dd_names = {
    1: "Linear waves",
    2: "Asymmetric billows",
    3: "Coherent vortices",
    4: "Breccia"
}

for ax, dd in zip(axs.flatten(), sorted(intervals_by_dd)):
    data = intervals_by_dd[dd]
    n_ev = len(event_times_by_dd[dd])
    mean_dd, std_dd = data.mean(), data.std(ddof=1)
    lambd_dd = 1/mean_dd

    ax.hist(data, bins=200, density=True, color='lightgreen', alpha=0.6,
            label=f'N={n_ev}\nMean={mean_dd:.1f}±{std_dd:.1f} yr')
    xs2 = np.linspace(0, data.max(), 200)
    ax.plot(xs2, exp_pdf(xs2, lambd_dd), 'forestgreen', lw=2,
            label=f'f(x)={lambd_dd:.3f}e^(-{lambd_dd:.3f}x)')

    # Title by name
    ax.set_title(dd_names.get(dd, f"Degree {dd}"))
    ax.legend(fontsize=8)
    ax.set_xlabel('Recurrence time (yr)')
    ax.set_ylabel('Probability')

fig.suptitle('Recurrence-Time PDFs per Deformation Degree')
plt.tight_layout(rect=[0,0.03,1,0.95])
plt.show()

thickness_by_dd = defaultdict(list)
for site in alloutcrops:
    for lyr in site["layers"]:
        if lyr["name"] == "Deformation layer" and lyr["vorticity"] is not None:
            dd = int(lyr["vorticity"])
            thickness_by_dd[dd].append(lyr["thickness"])

dd_vals = sorted(thickness_by_dd.keys())
means   = np.array([np.mean(thickness_by_dd[dd]) for dd in dd_vals])
stds    = np.array([np.std(thickness_by_dd[dd], ddof=1) for dd in dd_vals])
ses     = np.array([sem(thickness_by_dd[dd]) for dd in dd_vals])
x = np.array(dd_vals)  # [1,2,3,4]

label_map = {
    1: "Linear waves",
    2: "Asymmetric billows",
    3: "Coherent vortices",
    4: "Breccia"
}

# 2) Linear fit
slope, intercept, r_lin, p_lin, std_err = linregress(x, means)

# 3) Exponential fit y = A * exp(B x)
def exp_func(x, A, B):
    return A * np.exp(B * x)

popt, _ = curve_fit(exp_func, x, means, p0=(means[0], -0.2))
A, B = popt
# Compute R² for exponential
resid = means - exp_func(x, A, B)
ss_res = np.sum(resid**2)
ss_tot = np.sum((means - means.mean())**2)
r_exp = np.sqrt(1 - ss_res/ss_tot)

# 4) Plot
plt.figure(figsize=(8,5))

# a) Scatter with jitter
for xi, dd in zip(x, dd_vals):
    ys = thickness_by_dd[dd]
    jitter = (np.random.rand(len(ys)) - 0.5) * 0.2
    plt.scatter(xi + jitter, ys,
                s=30, facecolor='steelblue', edgecolor='white',
                alpha=0.6, zorder=1)

# b) Errorbars of the means
plt.errorbar(x, means, yerr=ses,
             fmt='o', markersize=8,
             markerfacecolor='black', markeredgecolor='black',
             ecolor='darkgreen', elinewidth=3, capsize=8, zorder=2)

# c) Annotate each mean ± std above point
for xi, μ, σ in zip(x, means, stds):
    plt.text(xi, μ + σ + 0.2,
             f"{μ:.2f}±{σ:.2f} m",
             ha='center', va='bottom', fontsize=9)

# d) Overlay fits
x_fit = np.linspace(x.min(), x.max(), 200)
y_lin = intercept + slope * x_fit
y_exp = exp_func(x_fit, A, B)

plt.plot(x_fit, y_lin, color='tomato', linestyle='--', lw=2,
         label=(
             f"Linear fit:\n"
             f"y = {slope:.3f}·x + {intercept:.3f}\n"
             f"$R^2$ = {r_lin**2:.2f}"
         ))

plt.plot(x_fit, y_exp, color='forestgreen', linestyle='-.', lw=2,
         label=(
             f"Exponential fit:\n"
             f"y = {A:.2f}·e^({B:.2f}x)\n"
             f"$R^2$ = {r_exp**2:.2f}"
         ))

# e) Total n
total_n = sum(len(thickness_by_dd[dd]) for dd in dd_vals)
plt.text(0.02, 0.58, f"n = {total_n}",
         transform=plt.gca().transAxes,
         fontsize=10, va='top', ha='left',
         bbox=dict(boxstyle='round', facecolor='white', edgecolor='gray'))

# f) Formatting
plt.xticks(x, [label_map[dd] for dd in dd_vals], rotation=30, ha='right')
plt.xlabel("Deformation Degree")
plt.ylabel("Seismite Thickness (m)")
plt.title("Thickness vs. Deformation Degree\nwith Linear & Exponential Fits")
plt.legend(fontsize=9, loc='upper left')
plt.tight_layout()
plt.show()

# — assume you already have:
#    icdp_resampled: 1D NumPy array of length N
#    desired_length: float, total length in meters (here ≈ 4.54)

N = len(icdp_resampled)
L = desired_length  # total span in m
dx = L / N          # sample spacing in m

# 1) Autocorrelation (normalized, 0…max-lag)
x = icdp_resampled - np.mean(icdp_resampled)
corr_full = np.correlate(x, x, mode='full')
corr = corr_full[N-1:]           # keep non-negative lags
corr /= corr[0]                  # normalize at lag=0
lags = np.arange(0, N) * dx      # in meters

# 2) FFT → spatial frequency spectrum
#    use rfft to get non-negative freqs only
fft_vals = np.fft.rfft(icdp_resampled - np.mean(icdp_resampled))
power   = np.abs(fft_vals)**2
freqs   = np.fft.rfftfreq(N, d=dx)  # cycles per meter

# 3) Plotting
fig, (ax1, ax2) = plt.subplots(2,1, figsize=(8,6), tight_layout=True)

# Autocorrelation
ax1.plot(lags, corr, color='seagreen', lw=1.5)
ax1.set_xlim(0, L)
ax1.set_xlabel("Lag (m)")
ax1.set_ylabel("Autocorrelation")
ax1.set_title("Autocorrelation of Compressed ICDP Boxcar")

# Power spectrum
ax2.plot(freqs, power, color='olive', lw=1.5)
ax2.set_xlim(0, freqs.max())
ax2.set_xlabel("Spatial frequency (cycles/m)")
ax2.set_ylabel("Power")
ax2.set_title("FFT Power Spectrum of Compressed ICDP Boxcar")

plt.show()