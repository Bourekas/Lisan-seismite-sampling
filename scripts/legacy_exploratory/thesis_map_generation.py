import os
import glob
import pandas as pd
import pygmt
import numpy as np

# ----------------------------------------------------------
# 1. PATHS & ICDP LOCATION
# ----------------------------------------------------------

OUTCROP_DIR = r"D:\Lisan\outcrop data files"

# If you KNOW the exact name of your master file, set it here.
# If None, the script will look for "outcrop_directory*.csv" and then all CSVs.
MASTER_FILE_EXPLICIT = None  # e.g. r"D:\Lisan\outcrop data files\outcrop_directory.csv"

# ICDP 5017-1 (Dead Sea Deep Drilling Project)
icdp_lat = 31.50805
icdp_lon = 35.4712167

# ----------------------------------------------------------
# 2. HELPER FUNCTIONS
# ----------------------------------------------------------

def fuzzy_detect_column(df, candidates, role=""):
    """
    Try to find a column in df:
      1. Exact name match in candidates.
      2. Fuzzy: lowercase column name contains 'lon' / 'lat' / 'name', etc.

    'candidates' should be a list of strings like ["lon", "Lon", "longitude", ...]
    """
    cols = list(df.columns)
    # Exact match first
    for c in candidates:
        if c in cols:
            print(f"[INFO] Using column '{c}' for {role}")
            return c

    # Fuzzy match by substring, case-insensitive
    lcandidates = [c.lower() for c in candidates]
    for col in cols:
        low = col.lower()
        for lc in lcandidates:
            if lc in low:
                print(f"[INFO] Fuzzy-match column '{col}' for {role}")
                return col

    raise KeyError(f"Could not find any of {candidates} (even fuzzily) in columns {cols} for {role}")


def find_master_file(outcrop_dir):
    """
    Decide which 'master' file (if any) to use.
    """
    if MASTER_FILE_EXPLICIT is not None:
        if os.path.exists(MASTER_FILE_EXPLICIT):
            print(f"[INFO] Using explicit master file: {MASTER_FILE_EXPLICIT}")
            return MASTER_FILE_EXPLICIT
        else:
            raise FileNotFoundError(f"MASTER_FILE_EXPLICIT set but not found: {MASTER_FILE_EXPLICIT}")

    # Try to find something like outcrop_directory*.csv
    pattern = os.path.join(outcrop_dir, "outcrop_directory*.csv")
    matches = glob.glob(pattern)
    if matches:
        print(f"[INFO] Found master file: {matches[0]}")
        return matches[0]

    print("[INFO] No master file found, will use per-outcrop CSV files.")
    return None


def load_outcrops_from_directory(outcrop_dir):
    """
    Reads your existing outcrop files and extracts:
    - outcrop_names
    - outcrop_lons
    - outcrop_lats
    """
    if not os.path.isdir(outcrop_dir):
        raise NotADirectoryError(f"OUTCROP_DIR does not exist or is not a directory: {outcrop_dir}")

    master = find_master_file(outcrop_dir)
    outcrop_names = []
    outcrop_lons  = []
    outcrop_lats  = []

    if master is not None:
        # ----- MODE 1: single master table -----
        print(f"[INFO] Loading master outcrop table: {master}")
        df = pd.read_csv(master)
        print("[INFO] Master columns:", list(df.columns))

        name_col = fuzzy_detect_column(df, ["outcrop", "Outcrop", "name", "Name"], role="name")
        lon_col  = fuzzy_detect_column(df, ["lon", "Lon", "longitude", "Longitude", "LONG"], role="longitude")
        lat_col  = fuzzy_detect_column(df, ["lat", "Lat", "latitude", "Latitude", "LAT"], role="latitude")

        outcrop_names = df[name_col].astype(str).tolist()
        outcrop_lons  = df[lon_col].astype(float).tolist()
        outcrop_lats  = df[lat_col].astype(float).tolist()

    else:
        # ----- MODE 2: one file per outcrop -----
        csv_files = sorted(glob.glob(os.path.join(outcrop_dir, "*.csv")))
        if not csv_files:
            raise FileNotFoundError(f"No CSV files found in {outcrop_dir}")

        print(f"[INFO] Found {len(csv_files)} CSV files:")
        for f in csv_files:
            print("   -", os.path.basename(f))

        for f in csv_files:
            print(f"[INFO] Reading {f}")
            df = pd.read_csv(f)
            print("[INFO] Columns:", list(df.columns))

            # Use the FIRST row as metadata carrier (lat/lon/name)
            lon_col = fuzzy_detect_column(df, ["lon", "Lon", "longitude", "Longitude", "LONG"], role="longitude")
            lat_col = fuzzy_detect_column(df, ["lat", "Lat", "latitude", "Latitude", "LAT"], role="latitude")

            try:
                name_col = fuzzy_detect_column(df, ["outcrop", "Outcrop", "name", "Name"], role="name")
                name = str(df.loc[0, name_col])
            except KeyError:
                # strip directory and extension
                name = os.path.splitext(os.path.basename(f))[0]
                print(f"[WARN] No name column found in {f}, using filename '{name}'")

            lon = float(df.loc[0, lon_col])
            lat = float(df.loc[0, lat_col])

            outcrop_names.append(name)
            outcrop_lons.append(lon)
            outcrop_lats.append(lat)

    print(f"[INFO] Loaded {len(outcrop_names)} outcrops.")
    return np.array(outcrop_names), np.array(outcrop_lons), np.array(outcrop_lats)


# ----------------------------------------------------------
# 3. LOAD YOUR OUTCROPS
# ----------------------------------------------------------

outcrop_names, outcrop_lons, outcrop_lats = load_outcrops_from_directory(OUTCROP_DIR)
print("[DEBUG] Example outcrops:")
for n, lo, la in list(zip(outcrop_names, outcrop_lons, outcrop_lats))[:5]:
    print(f"   {n}: lon={lo}, lat={la}")

# ----------------------------------------------------------
# 4. DEFINE MAP REGIONS AUTOMATICALLY FROM DATA + ICDP
# ----------------------------------------------------------

all_lons = np.concatenate([outcrop_lons, np.array([icdp_lon])])
all_lats = np.concatenate([outcrop_lats, np.array([icdp_lat])])

lon_min, lon_max = all_lons.min(), all_lons.max()
lat_min, lat_max = all_lats.min(), all_lats.max()

print(f"[INFO] lon range: {lon_min:.3f} – {lon_max:.3f}")
print(f"[INFO] lat range: {lat_min:.3f} – {lat_max:.3f}")

pad_zoom = 0.05
region_zoom = [
    lon_min - pad_zoom,
    lon_max + pad_zoom,
    lat_min - pad_zoom,
    lat_max + pad_zoom,
]

pad_big = 1.0
region_big = [
    lon_min - pad_big,
    lon_max + pad_big,
    lat_min - pad_big,
    lat_max + pad_big,
]

print("[INFO] region_zoom:", region_zoom)
print("[INFO] region_big :", region_big)

# ----------------------------------------------------------
# 5. MAKE THE TWO-PANEL MAP (BIG + ZOOM)
# ----------------------------------------------------------

fig = pygmt.Figure()

fig.subplot(
    nrows=1,
    ncols=2,
    figsize=("22c", "10c"),
    frame="lrtb",
    margins="0.5c",
)

# ------------------- PANEL 0: BIG REGION ------------------
with fig.subplot(panel=0):
    fig.coast(
        region=region_big,
        projection="M11c",
        shorelines="1/0.5p,black",
        land="lightgray",
        water="lightblue",
        frame=["af", "+tDead Sea region"],
    )

    fig.plot(
        x=outcrop_lons,
        y=outcrop_lats,
        style="t0.25c",
        pen="0.5p,black",
        color="red",
    )

    fig.plot(
        x=[icdp_lon],
        y=[icdp_lat],
        style="a0.4c",
        pen="0.7p,black",
        color="yellow",
    )

    fig.text(
        x=icdp_lon + 0.03,
        y=icdp_lat + 0.03,
        text="ICDP 5017-1",
        font="10p,Helvetica-Bold,black",
    )

    zw, ze, zs, zn = region_zoom
    fig.plot(
        x=[zw, ze, ze, zw, zw],
        y=[zs, zs, zn, zn, zs],
        pen="1p,blue",
    )

# ----------------- PANEL 1: ZOOMED STUDY AREA -------------
with fig.subplot(panel=1):
    fig.coast(
        region=region_zoom,
        projection="M11c",
        shorelines="1/0.5p,black",
        land="lightgray",
        water="lightblue",
        frame=["af", "+tLisan Fm. outcrops + ICDP 5017-1"],
    )

    fig.basemap(
        region=region_zoom,
        projection="M11c",
        frame=["xa0.1f0.05", "ya0.1f0.05", "WSen"],
    )

    fig.plot(
        x=outcrop_lons,
        y=outcrop_lats,
        style="c0.23c",
        pen="0.5p,black",
        color="red",
    )

    for name, lon, lat in zip(outcrop_names, outcrop_lons, outcrop_lats):
        fig.text(
            x=lon + 0.01,
            y=lat + 0.01,
            text=str(name),
            font="8p,Helvetica,black",
        )

    fig.plot(
        x=[icdp_lon],
        y=[icdp_lat],
        style="a0.45c",
        pen="0.7p,black",
        color="yellow",
    )

    fig.text(
        x=icdp_lon + 0.01,
        y=icdp_lat + 0.01,
        text="ICDP 5017-1",
        font="9p,Helvetica-Bold,black",
    )

# ----------------------------------------------------------
# 6. SAVE / SHOW
# ----------------------------------------------------------
fig.savefig("study_area_outcrops_icdp_5017.png")
fig.show()
