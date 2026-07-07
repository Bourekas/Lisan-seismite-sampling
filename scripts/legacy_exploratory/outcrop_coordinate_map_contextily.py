import os
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
import contextily as ctx
import pyproj

def extract_coordinate_from_csv(file_path):
    """
    Reads a CSV file and extracts the first valid coordinate from the "Coordinates" column.
    Assumes the coordinate format is: "lat, lon" (e.g., "31.3144750, 35.3743692").
    """
    try:
        df = pd.read_csv(file_path)
    except Exception as e:
        print(f"Error reading {file_path}: {e}")
        return None

    if 'Coordinates' not in df.columns:
        print(f"'Coordinates' column not found in {file_path}")
        return None

    # Loop through rows until a valid coordinate is found
    for idx, row in df.iterrows():
        coord = row['Coordinates']
        if pd.notnull(coord):
            try:
                # Remove extra quotes and split by comma
                parts = coord.replace('"', '').split(',')
                # Assume format is: latitude, longitude
                lat = float(parts[0].strip())
                lon = float(parts[1].strip())
                return {
                    'file': os.path.basename(file_path),
                    'lat': lat,
                    'lon': lon
                }
            except Exception as e:
                print(f"Error parsing coordinates in {file_path}: {e}")
                continue
    return None

def load_all_coordinates(csv_dir):
    """
    Loops through all CSV files in a given directory and extracts coordinates.
    """
    coords = []
    for file in os.listdir(csv_dir):
        if file.lower().endswith('.csv'):
            file_path = os.path.join(csv_dir, file)
            data = extract_coordinate_from_csv(file_path)
            if data:
                coords.append(data)
    return coords

# ---------------------- MAIN SCRIPT ---------------------- #

# Directory containing your CSV files
csv_dir = r"C:\Users\Parthonaax\Desktop\Lisan\outcrop data files"

# Load coordinates from all CSV files in the directory
coords_list = load_all_coordinates(csv_dir)
if not coords_list:
    raise ValueError("No valid coordinates found in the CSV files.")

# Create a DataFrame from the list of coordinates
df_coords = pd.DataFrame(coords_list)

# Create a GeoDataFrame with geometry points (WGS84)
gdf = gpd.GeoDataFrame(
    df_coords,
    geometry=gpd.points_from_xy(df_coords.lon, df_coords.lat),
    crs="EPSG:4326"
)

# Reproject GeoDataFrame to Web Mercator (EPSG:3857) for compatibility with basemaps
gdf = gdf.to_crs(epsg=3857)

# -------------------------------
# 1. Map of Israel with Outcrop Coordinates
# -------------------------------
# Define an approximate bounding box for Israel in lat/lon:
# Format: [lon_min, lat_min, lon_max, lat_max]
israel_bbox_ll = [34.2, 29.4, 35.9, 33.3]

# Convert the bounding box from EPSG:4326 to EPSG:3857 using pyproj
transformer = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)
xmin, ymin = transformer.transform(israel_bbox_ll[0], israel_bbox_ll[1])
xmax, ymax = transformer.transform(israel_bbox_ll[2], israel_bbox_ll[3])
israel_extent = [xmin, xmax, ymin, ymax]

# Create the figure and axis
fig, ax = plt.subplots(figsize=(10, 8))
gdf.plot(ax=ax, marker='o', color='red', markersize=50, label='Outcrop')
ax.set_title("Outcrop Coordinates on Topographic Map of Israel")
ax.set_xlim(israel_extent[0], israel_extent[1])
ax.set_ylim(israel_extent[2], israel_extent[3])

# Add a topographic basemap (Stamen Terrain)
ctx.add_basemap(ax, source=ctx.providers.Stamen.Terrain, crs=gdf.crs.to_string())

ax.legend()
plt.tight_layout()
plt.show()

# Optionally, save the figure by uncommenting the following line:
# fig.savefig(r"C:\Users\Parthonaax\Desktop\Lisan\israel_outcrops_map.png", dpi=300, bbox_inches="tight")

# -------------------------------
# 2. Topographic Map of the Masada Plain
# -------------------------------
# Define a bounding box for the Masada plain in lat/lon (adjust these coordinates as needed)
masada_bbox_ll = [35.35, 31.30, 35.38, 31.32]

# Transform the Masada bounding box to EPSG:3857
xmin_m, ymin_m = transformer.transform(masada_bbox_ll[0], masada_bbox_ll[1])
xmax_m, ymax_m = transformer.transform(masada_bbox_ll[2], masada_bbox_ll[3])
masada_extent = [xmin_m, xmax_m, ymin_m, ymax_m]

# Create the figure and axis for the Masada plain
fig2, ax2 = plt.subplots(figsize=(10, 8))
ax2.set_title("Topographic Map of the Masada Plain")
ax2.set_xlim(masada_extent[0], masada_extent[1])
ax2.set_ylim(masada_extent[2], masada_extent[3])

# Add the topographic basemap
ctx.add_basemap(ax2, source=ctx.providers.Stamen.Terrain, crs="EPSG:3857")

plt.tight_layout()
plt.show()

# Optionally, save the figure by uncommenting the following line:
# fig2.savefig(r"C:\Users\Parthonaax\Desktop\Lisan\masada_plain_map.png", dpi=300, bbox_inches="tight")
