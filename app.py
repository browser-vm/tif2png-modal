import io
import os
import tempfile
import subprocess
import modal
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import Response, RedirectResponse

# 1. Define the Modal App and the required container Image
app = modal.App("satellite-tif-converter")

# We use a Debian slim image and install geospatial/image processing libraries
# Added p7zip-full for zip compression and Pillow for PNG conversion
image = modal.Image.debian_slim(python_version="3.11").apt_install(
    "p7zip-full"
).pip_install(
    "fastapi[standard]",
    "python-multipart",
    "rasterio",
    "numpy",
    "scikit-image",
    "Pillow"
)

# 2. Initialize the FastAPI app
web_app = FastAPI(
    title="Multispectral to RGB Converter",
    description="API to convert multi-band TIFs to optimized RGB TIFs.",
    version="1.0"
)

def get_optimized_data(file_bytes: bytes, r_band: int, g_band: int, b_band: int, gamma: float):
    """
    Reads a multispectral TIF from bytes, extracts R,G,B bands, applies
    highlight optimization, and returns the 8-bit array and spatial profile.
    """
    import rasterio
    import numpy as np
    from skimage import exposure

    try:
        with rasterio.MemoryFile(file_bytes) as src_memfile:
            with src_memfile.open() as src:
                if max(r_band, g_band, b_band) > src.count:
                    raise ValueError(f"Requested band exceeds available bands ({src.count}) in the TIF.")

                r = src.read(r_band)
                g = src.read(g_band)
                b = src.read(b_band)
                profile = src.profile

        stack = np.dstack((r, g, b))

        valid_mask = stack > 0
        if np.any(valid_mask):
            p_low, p_high = np.percentile(stack[valid_mask], (2, 98))
        else:
            p_low, p_high = np.percentile(stack, (2, 98))

        stretched = exposure.rescale_intensity(
            stack, 
            in_range=(p_low, p_high), 
            out_range=(0, 255)
        )
        
        if gamma != 1.0:
            stretched = exposure.adjust_gamma(stretched, gamma)

        stack_8bit = stretched.astype(np.uint8)

        profile.update(
            dtype=rasterio.uint8,
            count=3,
            photometric='RGB',
            compress='lzw',
            nodata=0
        )

        return stack_8bit, profile

    except Exception as e:
        raise Exception(f"Error processing image: {str(e)}")

def create_tif_bytes(stack_8bit, profile) -> bytes:
    import rasterio
    out_memfile = rasterio.MemoryFile()
    with out_memfile.open(**profile) as dest:
        dest.write(stack_8bit[:, :, 0], 1)
        dest.write(stack_8bit[:, :, 1], 2)
        dest.write(stack_8bit[:, :, 2], 3)
    return out_memfile.read()

def create_png_bytes(stack_8bit) -> bytes:
    from PIL import Image
    img = Image.fromarray(stack_8bit)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()

# 3. Define the Web Endpoints

@web_app.get("/", include_in_schema=False)
async def docs_redirect():
    """Redirects the base URL to the auto-generated Swagger UI docs."""
    return RedirectResponse(url="/docs")

@web_app.post("/convert")
async def convert_endpoint(
    file: UploadFile = File(..., description="The multispectral TIF/TIFF file"),
    r_band: int = Form(4, description="Index for the Red band (e.g., 4 for Landsat-8/Sentinel-2)"),
    g_band: int = Form(3, description="Index for the Green band"),
    b_band: int = Form(2, description="Index for the Blue band"),
    gamma: float = Form(1.0, description="Gamma correction (e.g., 0.8 to brighten midtones, 1.2 to darken)")
):
    if not file.filename.lower().endswith(('.tif', '.tiff')):
        raise HTTPException(status_code=400, detail="File must be a .tif or .tiff")

    try:
        file_bytes = await file.read()
        stack_8bit, profile = get_optimized_data(file_bytes, r_band, g_band, b_band, gamma)
        processed_bytes = create_tif_bytes(stack_8bit, profile)
        
        return Response(
            content=processed_bytes, 
            media_type="image/tiff",
            headers={
                "Content-Disposition": f'attachment; filename="rgb_optimized_{file.filename}"'
            }
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@web_app.post("/convert-png")
async def convert_png_endpoint(
    file: UploadFile = File(..., description="The multispectral TIF/TIFF file"),
    r_band: int = Form(4, description="Index for the Red band"),
    g_band: int = Form(3, description="Index for the Green band"),
    b_band: int = Form(2, description="Index for the Blue band"),
    gamma: float = Form(1.0, description="Gamma correction")
):
    if not file.filename.lower().endswith(('.tif', '.tiff')):
        raise HTTPException(status_code=400, detail="File must be a .tif or .tiff")

    try:
        file_bytes = await file.read()
        stack_8bit, _ = get_optimized_data(file_bytes, r_band, g_band, b_band, gamma)
        png_bytes = create_png_bytes(stack_8bit)
        
        base_name = os.path.splitext(file.filename)[0]
        return Response(
            content=png_bytes, 
            media_type="image/png",
            headers={
                "Content-Disposition": f'attachment; filename="rgb_optimized_{base_name}.png"'
            }
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@web_app.post("/convert-zip")
async def convert_zip_endpoint(
    file: UploadFile = File(..., description="The multispectral TIF/TIFF file"),
    r_band: int = Form(4, description="Index for the Red band"),
    g_band: int = Form(3, description="Index for the Green band"),
    b_band: int = Form(2, description="Index for the Blue band"),
    gamma: float = Form(1.0, description="Gamma correction")
):
    if not file.filename.lower().endswith(('.tif', '.tiff')):
        raise HTTPException(status_code=400, detail="File must be a .tif or .tiff")

    try:
        file_bytes = await file.read()
        stack_8bit, profile = get_optimized_data(file_bytes, r_band, g_band, b_band, gamma)
        
        tif_bytes = create_tif_bytes(stack_8bit, profile)
        png_bytes = create_png_bytes(stack_8bit)
        
        base_name = os.path.splitext(file.filename)[0]
        
        with tempfile.TemporaryDirectory() as tmpdir:
            tif_path = os.path.join(tmpdir, f"rgb_optimized_{base_name}.tif")
            png_path = os.path.join(tmpdir, f"rgb_optimized_{base_name}.png")
            zip_path = os.path.join(tmpdir, f"rgb_optimized_{base_name}.zip")
            
            with open(tif_path, "wb") as f: f.write(tif_bytes)
            with open(png_path, "wb") as f: f.write(png_bytes)
            
            # Compress files using 7z with requested flags
            cmd = [
                "7z", "a", "-tzip", "-mx=9", "-mmt=63", 
                zip_path, 
                os.path.basename(tif_path), 
                os.path.basename(png_path)
            ]
            subprocess.run(cmd, cwd=tmpdir, check=True, capture_output=True)
            
            with open(zip_path, "rb") as f:
                zip_bytes = f.read()

        return Response(
            content=zip_bytes, 
            media_type="application/zip",
            headers={
                "Content-Disposition": f'attachment; filename="rgb_optimized_{base_name}.zip"'
            }
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# 4. Mount the FastAPI app to Modal
@app.function(image=image, memory=2048, cpu=64) # Added cpu=64 to reserve 64 CPU cores
@modal.asgi_app()
def fastapi_app():
    return web_app