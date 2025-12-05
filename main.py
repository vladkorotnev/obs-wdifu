import logging
logging.basicConfig(level=logging.INFO)
import asyncio
import simpleobsws
from simpleobsws import Request
import toml
import os
import argparse
import base64
import io
import time
from PIL import Image, ImageDraw
from typing import Dict, Any
import cv2
import numpy as np
import pdb

# Load config
config_path = os.path.dirname(os.path.realpath(__file__)) + "/config.toml"
CFG = toml.load(config_path)

# Parse command line arguments
parser = argparse.ArgumentParser()
parser.add_argument("--template", type=str, help="Path to sensing template TOML file")
parser.add_argument("--preview", action="store_true", help="Show preview window")
args = parser.parse_args()

# Load sensing config from template if provided, otherwise use default
if args.template:
    template_cfg = toml.load(args.template)
    sensing_cfg = template_cfg.get("sensing", CFG["sensing"])
else:
    sensing_cfg = CFG["sensing"]

# OBS WebSocket setup
parameters = simpleobsws.IdentificationParameters()
parameters.eventSubscriptions = (1 << 0) | (1 << 2)  # General and Scenes categories
ws = simpleobsws.WebSocketClient(
    url=CFG["obs"]["address"],
    password=CFG["obs"]["password"],
    identification_parameters=parameters
)

# State management
class ReplayState:
    def __init__(self):
        self.is_monitoring = False
        self.last_trigger_time = 0
        self.preview_window = None
        self.last_frame = None
        self.region_last_values = {}  # Track previous average for each region
        
    def should_trigger(self) -> bool:
        current_time = time.time()
        cooldown = CFG["obs"]["cooldown_interval_ms"] / 1000.0
        if current_time - self.last_trigger_time >= cooldown:
            self.last_trigger_time = current_time
            return True
        return False

state = ReplayState()

async def on_scene_changed(message):
    """Handle scene change events"""
    scene_name = message.eventData.get("sceneName")
    if scene_name == sensing_cfg["scene_name"]:
        logging.info(f"Switched to monitoring scene: {scene_name}")
        await start_monitoring()
    else:
        logging.info(f"Switched away from monitoring scene to: {scene_name}")
        await stop_monitoring()

async def start_monitoring():
    """Start monitoring for motion changes"""
    if state.is_monitoring:
        return
    
    state.is_monitoring = True
    logging.info("Starting replay buffer and motion detection")
    
    try:
        # Start replay buffer
        await ws.call(Request("StartReplayBuffer"))
        logging.info("Replay buffer started")
    except Exception as e:
        logging.error(f"Failed to start replay buffer: {e}")
        state.is_monitoring = False
        return
    
    # Start monitoring loop
    asyncio.create_task(monitoring_loop())

async def stop_monitoring():
    """Stop monitoring and save any pending state"""
    state.is_monitoring = False
    logging.info("Stopping motion detection and replay buffer")
    
    try:
        await ws.call(Request("StopReplayBuffer"))
        logging.info("Replay buffer stopped")
    except Exception as e:
        logging.error(f"Failed to stop replay buffer: {e}")
    
    if state.preview_window:
        close_preview()

async def monitoring_loop():
    """Main loop for motion detection"""
    interval_ms = int(CFG["obs"]["process_interval_ms"])
    interval_sec = interval_ms / 1000.0
    
    while state.is_monitoring:
        try:
            # Get screenshot of the source
            response = await ws.call(
                Request("GetSourceScreenshot",
                {
                    "sourceName": sensing_cfg["source_name"],
                    "imageFormat": "png"
                })
            )
            
            image_data = response.responseData.get("imageData")
            if image_data:
                # Remove data URI prefix if present
                if image_data.startswith("data:image"):
                    image_data = image_data.split(",", 1)[1]
                # Decode base64 image
                image_bytes = base64.b64decode(image_data)
                current_frame = Image.open(io.BytesIO(image_bytes))
                state.last_frame = current_frame
                
                # Check regions for motion
                triggered = await check_regions(current_frame)
                
                if triggered and state.should_trigger():
                    logging.info("Motion detected! Saving replay buffer")
                    try:
                        await ws.call(Request("SaveReplayBuffer"))
                        logging.info("Replay buffer saved")
                    except Exception as e:
                        logging.error(f"Failed to save replay buffer: {e}")
                
                # Update preview if enabled
                if args.preview:
                    update_preview(current_frame, triggered)
            await asyncio.sleep(interval_sec)
            
        except Exception as e:
            logging.error(f"Error in monitoring loop: {e}")
            if args.preview:
                raise e
            await asyncio.sleep(interval_sec)

async def check_regions(frame: Image.Image) -> bool:
    """Check all regions for motion changes"""
    any_triggered = False
    blocked = False
    
    for region in sensing_cfg.get("regions", []):
        if region.get("kind") == "blocker":
            if await check_blocker_region(frame, region):
                logging.info("Blocker region trigged, no sensing")
                blocked = True

    for region in sensing_cfg.get("regions", []):
        if region.get("kind") == "trigger":
            if await check_trigger_region(frame, region):
                any_triggered = True
    
    return any_triggered and not blocked

async def check_blocker_region(frame: Image.Image, region: Dict[str, Any]) -> bool:
    x = region.get("x", 0)
    y = region.get("y", 0)
    w = region.get("w", 0)
    h = region.get("h", 0)
    channels = region.get("channels", ["r", "g", "b"])
    min_threshold = region.get("min_threshold", 0)
    max_threshold = region.get("max_threshold", 255)
    region["sts"] = "idle"
    
    # Crop region from frame
    crop_box = (x, y, x + w, y + h)
    region_image = frame.crop(crop_box)
    
    # Process channels
    processed_image = process_channels(region_image, channels, False)
    
    # Calculate average pixel value
    pixel_data = list(processed_image.getdata())
    if not pixel_data:
        return False
    
    delta = sum(pixel_data) / len(pixel_data)
    region["delta"] = delta

    if delta > min_threshold and delta <= max_threshold:
        region["sts"] = "trig"
        return True
    
    return False


async def check_trigger_region(frame: Image.Image, region: Dict[str, Any]) -> bool:
    x = region.get("x", 0)
    y = region.get("y", 0)
    w = region.get("w", 0)
    h = region.get("h", 0)
    channels = region.get("channels", ["r", "g", "b"])
    min_threshold = region.get("min_threshold", 0)
    max_threshold = region.get("max_threshold", 255)
    region["sts"] = "idle"
    
    # Crop region from frame
    crop_box = (x, y, x + w, y + h)
    region_image = frame.crop(crop_box)
    
    # Process channels
    processed_image = process_channels(region_image, channels, True)
    
    # Calculate average pixel value
    pixel_data = list(processed_image.getdata())
    if not pixel_data:
        return False
    
    region_id = f"{x},{y},{w},{h},{','.join(channels)}"
    
    old_pixel_data = state.region_last_values.get(region_id)
    if not old_pixel_data or len(pixel_data) != len(old_pixel_data):
        state.region_last_values[region_id] = pixel_data
        return False
    
    diff = [0] * len(pixel_data)

    for i in range(0, len(pixel_data)):
        diff[i] = abs(pixel_data[i] - old_pixel_data[i])

    delta = sum(diff) / len(diff)
    region["delta"] = delta
    state.region_last_values[region_id] = pixel_data
    
    # Check thresholds
    if delta > max_threshold:
        logging.warning(f"Region max threshold exceeded (delta {delta:.2f} > {max_threshold})")
        region["sts"] = "over"
        return False
    
    if min_threshold <= delta <= max_threshold:
        logging.debug(f"Region triggered: delta {delta:.2f}")
        region["sts"] = "trig"
        return True
    
    return False

def process_channels(image: Image.Image, channels: list, normalize: bool) -> Image.Image:
    """Process image to show only selected channels, averaged to grayscale"""
    # Convert to RGB if needed
    if image.mode != "RGB":
        image = image.convert("RGB")
    
    # Extract pixel data
    pixels = image.load()
    width, height = image.size
    
    # Create grayscale image from selected channels
    output = Image.new("L", (width, height))
    output_pixels = output.load()
    
    minval = 255.0
    maxval = 0.0
    for y in range(height):
        for x in range(width):
            r, g, b = pixels[x, y][:3]  # Get RGB, ignore alpha if present
            
            values = []
            if "r" in channels:
                values.append(r)
            if "g" in channels:
                values.append(g)
            if "b" in channels:
                values.append(b)
            
            # Average the selected channels
            avg = int(sum(values) / len(values)) if values else 0
            output_pixels[x, y] = avg
            if avg < minval:
                minval = avg
            if avg > maxval:
                maxval = avg

    # Normalize the image
    if normalize:
        for y in range(height):
            for x in range(width):
                if maxval != minval:
                    output_pixels[x, y] = output_pixels[x, y] - minval
                    output_pixels[x, y] = int(output_pixels[x, y] / (maxval - minval) * 255)
                else:
                    output_pixels[x, y] = 0
    
    return output

def update_preview(frame: Image.Image, triggered: bool):
    """Update preview window with current frame and region overlays"""
    if not args.preview:
        return
    
    # Create a copy for drawing
    display_frame = frame.copy()
    draw = ImageDraw.Draw(display_frame)
    
    for region in sensing_cfg.get("regions", []):
        x = region.get("x", 0)
        y = region.get("y", 0)
        w = region.get("w", 0)
        h = region.get("h", 0)
        
        # Determine border color based on state
        if region.get("sts") == "trig":
            color = (0, 255, 0)  # Green - triggered
        elif region.get("sts") == "over":
            color = (255, 255, 0)  # yellow - over
        else:
            color = (255, 0, 0)  # Red - idle
        
        # Draw rectangle
        draw.rectangle([x, y, x + w, y + h], outline=color, width=2)
        draw.text([x+w, y+h], str(region.get("delta")), color)
    
    # Convert PIL image to OpenCV format
    cv_img = cv2.cvtColor(np.array(display_frame), cv2.COLOR_RGB2BGR)
    cv2.imshow('OBS Instant Replay Motion Preview', cv_img)
    cv2.waitKey(1)
    state.preview_window = display_frame
    logging.debug("Preview updated")

def close_preview():
    """Close the preview window"""
    cv2.destroyAllWindows()
    state.preview_window = None
    logging.info("Preview window closed")

async def init():
    logging.info("Connecting to OBS")
    await ws.connect()
    await ws.wait_until_identified()
    logging.info("Connected to OBS")
    
    # Set up event handlers
    ws.register_event_callback(on_scene_changed, "SceneChanged")
    
    # Check current scene and start monitoring if needed
    response = await ws.call(Request("GetCurrentProgramScene"))
    current_scene = response.responseData.get("currentProgramSceneName")
    if current_scene == sensing_cfg["scene_name"]:
        await start_monitoring()

async def main():
    await init()
    try:
        while True:
            await asyncio.sleep(100)
    except KeyboardInterrupt:
        logging.info("Shutting down")
        await stop_monitoring()
        await ws.disconnect()

if __name__ == "__main__":
    asyncio.run(main())