#!/usr/bin/env bash
# ===========================================================================
# setup_cds.sh — Configure the Copernicus CDS API key
# ===========================================================================
# Run this ONCE before downloading ERA5 data.
#
# What this does:
#   1. Checks if ~/.cdsapirc already exists (skips if so)
#   2. Prompts for your CDS UID and API key
#   3. Writes ~/.cdsapirc
#   4. Tests the connection
#
# How to get your CDS credentials:
#   1. Register at: https://cds.climate.copernicus.eu
#   2. Log in and go to: https://cds.climate.copernicus.eu/profile
#   3. Copy your "Personal Access Token" (the API key)
#   4. Run this script and paste it when prompted.
# ===========================================================================

set -euo pipefail

CDSAPIRC="$HOME/.cdsapirc"
CDS_URL="https://cds.climate.copernicus.eu/api"

echo ""
echo "========================================"
echo " Copernicus CDS API Setup"
echo "========================================"

# --- Check if key already exists ---
if [[ -f "$CDSAPIRC" ]]; then
    echo "✅ ~/.cdsapirc already exists:"
    cat "$CDSAPIRC"
    echo ""
    read -rp "Overwrite? [y/N] " confirm
    if [[ "$confirm" != "y" && "$confirm" != "Y" ]]; then
        echo "Keeping existing key. Exiting."
        exit 0
    fi
fi

# --- Prompt for credentials ---
echo ""
echo "Go to: https://cds.climate.copernicus.eu/profile"
echo "Copy your Personal Access Token (the long hex string after 'Key:')."
echo ""
read -rp "Paste your CDS API key (Personal Access Token): " API_KEY

if [[ -z "$API_KEY" ]]; then
    echo "❌ No key provided. Aborting."
    exit 1
fi

# --- Write ~/.cdsapirc ---
cat > "$CDSAPIRC" <<EOF
url: ${CDS_URL}
key: ${API_KEY}
EOF

chmod 600 "$CDSAPIRC"
echo ""
echo "✅ Written to $CDSAPIRC"
cat "$CDSAPIRC"

# --- Test the connection ---
echo ""
echo "Testing CDS API connection..."

python3 - <<'PYEOF'
import cdsapi
try:
    c = cdsapi.Client(quiet=True)
    print("✅ CDS API connection successful!")
except Exception as e:
    print(f"❌ CDS API connection failed: {e}")
    print("   Check your key at https://cds.climate.copernicus.eu/profile")
    exit(1)
PYEOF

echo ""
echo "========================================"
echo " All done! You can now run:"
echo ""
echo "   # Option A: Pre-download GRIB files (recommended)"
echo "   python scripts/download_era5.py --start-year 1979 --end-year 2023"
echo "   anemoi-datasets create configs/dataset/mjo_era5_local.yaml data/era5_mjo_raw.zarr"
echo ""
echo "   # Option B: Let anemoi-datasets stream directly from CDS"
echo "   anemoi-datasets create configs/dataset/mjo_era5.yaml data/era5_mjo_raw.zarr"
echo "========================================"
