"""Refactored visualization utilities for climate model outputs with tiling support."""

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.distributed as dist
from dataclasses import dataclass
from typing import Tuple, List, Optional, Dict, Any
import logging
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from scipy.stats import rankdata

import re

from ..data.processing.era5_constants import VAR_TO_UNIT as ERA5_VAR_TO_UNIT
from ..data.processing.cmip6_constants import VAR_TO_UNIT as CMIP6_VAR_TO_UNIT
from climate_learn.data.processing.era5_constants import CONSTANTS

# Configure logging
logger = logging.getLogger(__name__)

# Constants
FIGURE_DPI = 100
DEFAULT_COLORMAP = "coolwarm"
FLIP_REQUIRED_SOURCES = {"ERA5", "PRISM", "DAYMET","HRRR"}


@dataclass
class TileCoordinates:
    """Container for tile coordinate mappings.

    Manages three coordinate systems:
    1. Global: Position in full image
    2. Tile: Portion to extract from processed tile
    3. Result: Placement in final stitched image
    """

    # Global coordinates in the full image
    xi1: int  # Start x coordinate in input image
    xi2: int  # End x coordinate in input image
    yi1: int  # Start y coordinate in input image
    yi2: int  # End y coordinate in input image

    # Global coordinates in the full output image
    xo1: int  # Start x coordinate in output image
    xo2: int  # End x coordinate in output image
    yo1: int  # Start y coordinate in output image
    yo2: int  # End y coordinate in output image

    # Tile extraction coordinates (accounting for overlap)
    xi1t: int  # Start x to extract from input tile
    xi2t: int  # End x to extract from input tile
    yi1t: int  # Start y to extract from input tile
    yi2t: int  # End y to extract from input tile
    xo1t: int  # Start x to extract from output tile
    xo2t: int  # End x to extract from output tile
    yo1t: int  # Start y to extract from output tile
    yo2t: int  # End y to extract from output tile

    # Final placement coordinates in stitched result
    xi1r: int  # Start x in final input result
    xi2r: int  # End x in final input result
    yi1r: int  # Start y in final input result
    yi2r: int  # End y in final input result
    xo1r: int  # Start x in final output result
    xo2r: int  # End x in final output result
    yo1r: int  # Start y in final output result
    yo2r: int  # End y in final output result


@dataclass
class VisualizationConfig:
    """Configuration for visualization parameters."""

    figure_dpi: int = FIGURE_DPI
    colormap: str = DEFAULT_COLORMAP
    save_intermediate: bool = False
    compute_metrics: bool = True
    flip_for_source: bool = True
    save_numpy: bool = True
    verbose: bool = True


class TileProcessor:
    """Handles tile-based processing for large images."""

    def __init__(
        self,
        div: int,
        overlap: int,
        input_shape: Tuple[int, int],
        output_shape: Tuple[int, int],
        superres_mag: int,
    ):
        """Initialize tile processor with given parameters."""
        self.div = div  # Number of divisions per dimension
        self.overlap = overlap  # Overlap between tiles
        self.yinp, self.xinp = input_shape  # Input height and width
        self.yout, self.xout = output_shape  # Output height and width
        self.hmul = self.xout // self.xinp
        self.vmul = self.yout // self.yinp

        # Calculate overlap values
        if overlap % 2 == 0:
            self.top = self.bottom = overlap // 2
            self.left = self.right = overlap // 2 * 2
        else:
            self.left = overlap // 2 * 2
            self.right = (overlap // 2 + 1) * 2
            self.top = overlap // 2
            self.bottom = overlap // 2 + 1

        logger.debug(
            f"TileProcessor initialized: div={div}, overlap={overlap}, "
            f"input_shape={input_shape}, output_shape={output_shape}"
        )

    def get_tile_coordinates(self, hindex: int, vindex: int) -> TileCoordinates:
        """Calculate coordinates for a specific tile."""
        if self.div == 1:
            # No tiling - use full image
            return TileCoordinates(
                xi1=0,
                xi2=self.xinp,
                yi1=0,
                yi2=self.yinp,
                xo1=0,
                xo2=self.xout,
                yo1=0,
                yo2=self.yout,
                xi1t=0,
                xi2t=self.xinp,
                yi1t=0,
                yi2t=self.yinp,
                xo1t=0,
                xo2t=self.xout,
                yo1t=0,
                yo2t=self.yout,
                xi1r=0,
                xi2r=self.xinp,
                yi1r=0,
                yi2r=self.yinp,
                xo1r=0,
                xo2r=self.xout,
                yo1r=0,
                yo2r=self.yout,
            )

        # Calculate base coordinates
        coords = self._calculate_base_coords(hindex, vindex)
        coords = self._apply_overlap_adjustments(coords, hindex, vindex)
        coords = self._calculate_tile_internal_coords(coords, hindex, vindex)

        return coords

    def _calculate_base_coords(self, hindex: int, vindex: int) -> TileCoordinates:
        """Calculate base tile coordinates without overlap."""
        xi1 = self.xinp // self.div * hindex
        xi2 = self.xinp // self.div * (hindex + 1)
        yi1 = self.yinp // self.div * vindex
        yi2 = self.yinp // self.div * (vindex + 1)

        xo1 = self.xout // self.div * hindex
        xo2 = self.xout // self.div * (hindex + 1)
        yo1 = self.yout // self.div * vindex
        yo2 = self.yout // self.div * (vindex + 1)

        # Result placement is same as base for now
        return TileCoordinates(
            xi1=xi1,
            xi2=xi2,
            yi1=yi1,
            yi2=yi2,
            xo1=xo1,
            xo2=xo2,
            yo1=yo1,
            yo2=yo2,
            xi1t=0,
            xi2t=0,
            yi1t=0,
            yi2t=0,
            xo1t=0,
            xo2t=0,
            yo1t=0,
            yo2t=0,
            xi1r=xi1,
            xi2r=xi2,
            yi1r=yi1,
            yi2r=yi2,
            xo1r=xo1,
            xo2r=xo2,
            yo1r=yo1,
            yo2r=yo2,
        )

    def _apply_overlap_adjustments(
        self, coords: TileCoordinates, hindex: int, vindex: int
    ) -> TileCoordinates:
        """Apply overlap adjustments to tile coordinates."""
        # Horizontal adjustments
        if hindex == 0:
            coords.xi2 += self.left
            coords.xo2 += self.left * self.hmul
        else:
            coords.xi1 -= self.left
            coords.xo1 -= self.left * self.hmul

        if hindex == self.div - 1:
            coords.xi1 -= self.right
            coords.xo1 -= self.right * self.hmul
        else:
            coords.xi2 += self.right
            coords.xo2 += self.right * self.hmul

        # Vertical adjustments
        if vindex == 0:
            coords.yi2 += self.top
            coords.yo2 += self.top * self.vmul
        else:
            coords.yi1 -= self.top
            coords.yo1 -= self.top * self.vmul

        if vindex == self.div - 1:
            coords.yi1 -= self.bottom
            coords.yo1 -= self.bottom * self.vmul
        else:
            coords.yi2 += self.bottom
            coords.yo2 += self.bottom * self.vmul

        return coords

    def _calculate_tile_internal_coords(
        self, coords: TileCoordinates, hindex: int, vindex: int
    ) -> TileCoordinates:
        """Calculate internal tile coordinates for extraction."""
        # Horizontal internal coords
        if hindex == 0:
            coords.xi1t = 0
            coords.xi2t = self.xinp // self.div
            coords.xo1t = 0
            coords.xo2t = self.xout // self.div
        elif hindex == self.div - 1:
            coords.xi1t = self.left + self.right
            coords.xi2t = coords.xi1t + self.xinp // self.div
            coords.xo1t = (self.left + self.right) * self.hmul
            coords.xo2t = coords.xo1t + self.xout // self.div
        else:
            coords.xi1t = self.left
            coords.xi2t = coords.xi1t + self.xinp // self.div
            coords.xo1t = self.left * self.hmul
            coords.xo2t = coords.xo1t + self.xout // self.div

        # Vertical internal coords
        if vindex == 0:
            coords.yi1t = 0
            coords.yi2t = self.yinp // self.div
            coords.yo1t = 0
            coords.yo2t = self.yout // self.div
        elif vindex == self.div - 1:
            coords.yi1t = self.top + self.bottom
            coords.yi2t = coords.yi1t + self.yinp // self.div
            coords.yo1t = (self.top + self.bottom) * self.vmul
            coords.yo2t = coords.yo1t + self.yout // self.div
        else:
            coords.yi1t = self.top
            coords.yi2t = coords.yi1t + self.yinp // self.div
            coords.yo1t = self.top * self.vmul
            coords.yo2t = coords.yo1t + self.yout // self.div

        return coords


def min_max_normalize(data: np.ndarray) -> np.ndarray:
    """Normalize data to [0, 1] range.

    Handles edge case where all values are identical (returns zeros).
    """
    min_val = data.min()
    max_val = data.max()
    if max_val - min_val == 0:
        return np.zeros_like(data)
    return (data - min_val) / (max_val - min_val)


def clip_replace_constant(y, yhat, out_variables):
    """
    y:    ground truth [B, C, H, W]
    yhat: model output [B, C, H, W], requires grad
    """

    output = yhat.clone()

    # ---- Enforce non-negative precipitation ----
    if "total_precipitation_24hr" in out_variables:
        prcp_index = out_variables.index("total_precipitation_24hr")

        output[:, prcp_index] = torch.clamp(yhat[:, prcp_index], min=0.0)

    # ---- Replace constants with ground truth (no grad) ----
    for i, var in enumerate(out_variables):
        if var in CONSTANTS:

            output[:, i] = y[:, i].detach()

    return output




def should_flip_image(src: str) -> bool:
    """Check if image should be flipped vertically based on data source."""
    return any(source in src for source in FLIP_REQUIRED_SOURCES)


def get_variable_with_units(variable: str, src: str) -> str:
    """Get variable name with units based on data source."""
    if "ERA5" in src:
        return f"{variable} ({ERA5_VAR_TO_UNIT.get(variable, '')})"
    elif src == "CMIP6":
        return f"{variable} ({CMIP6_VAR_TO_UNIT.get(variable, '')})"
    else:
        return variable


def load_test_sample(dm_vis, index: int) -> Tuple[torch.Tensor, torch.Tensor, Any, Any]:
    """Load a specific test sample from the data module."""
    counter = 0
    adj_index = None

    for batch in dm_vis.test_dataloader():
        x, y = batch[:2]
        in_variables = batch[2]
        out_variables = batch[3]

        batch_size = x.shape[0]
        if index in range(counter, counter + batch_size):
            adj_index = index - counter
            return x, y, adj_index, (in_variables, out_variables)
        counter += batch_size

    raise RuntimeError(f"Index {index} not found in test dataset")

class StackedRandomGenerator:
	def __init__(self, device, seeds):
		super().__init__()
		self.generators = [torch.Generator(device).manual_seed(int(seed) % (1 << 32)) for seed in seeds]

	def randn(self, size, **kwargs):
		assert size[0] == len(self.generators)
		return torch.stack([torch.randn(size[1:], generator=gen, **kwargs) for gen in self.generators])

	def randn_like(self, input):
		return self.randn(input.shape, dtype=input.dtype, layout=input.layout, device=input.device)

	def randint(self, *args, size, **kwargs):
		assert size[0] == len(self.generators)
		return torch.stack([torch.randint(*args, size=size[1:], generator=gen, **kwargs) for gen in self.generators])

def parse_int_list(s):
	if isinstance(s, list): return s
	ranges = []
	range_re = re.compile(r'^(\d+)-(\d+)$')
	for p in s.split(','):
		m = range_re.match(p)
		if m:
			ranges.extend(range(int(m.group(1)), int(m.group(2))+1))
		else:
			ranges.append(int(p))
	return ranges

def edm_sampler(
	net, latents, conditions, y_tile, in_variables, out_variables, class_labels=None, randn_like=torch.randn_like,
	num_steps=18, sigma_min=0.002, sigma_max=80, rho=7,
	S_churn=0, S_min=0, S_max=float('inf'), S_noise=1,
):

    if torch.distributed.get_rank()==0:
        print("num_steps",num_steps,"sigma_min",sigma_min,"sigma_max",sigma_max,"rho",rho,flush=True)

    # Time step discretization.
    #step_indices = torch.arange(num_steps, dtype=torch.float64, device=latents.device)
    step_indices = torch.arange(num_steps, dtype=torch.float32, device=latents.device)
    t_steps = (sigma_max ** (1 / rho) + step_indices / (num_steps - 1) * (sigma_min ** (1 / rho) - sigma_max ** (1 / rho))) ** rho
   

    t_steps = torch.cat([torch.as_tensor(t_steps).to(latents.device), torch.zeros_like(t_steps[:1])]) # t_N = 0

    #x_next = latents.to(torch.float64) * t_steps[0]
    x_next = latents.to(torch.float32) * t_steps[0]



    x_next = torch.unsqueeze(x_next,dim = 1)

    for i, (t_cur, t_next) in enumerate(zip(t_steps[:-1], t_steps[1:])): # 0, ..., N-1

        x_cur = x_next

        # Increase noise temporarily.
        gamma = min(S_churn / num_steps, np.sqrt(2) - 1) if S_min <= t_cur <= S_max else 0
        t_hat = torch.as_tensor(t_cur + gamma * t_cur).to(latents.device)
        x_hat = x_cur + (t_hat ** 2 - t_cur ** 2).sqrt() * S_noise * randn_like(x_cur)

        # Euler step.
        #denoised = net(x_hat, t_hat, conditions, class_labels).to(torch.float64)
        denoised = net.forward(x_hat, in_variables, out_variables,t_hat, conditions)

        d_cur = (x_hat.squeeze(dim=1) - denoised) / t_hat
        x_next = x_hat.squeeze(dim=1) + (t_next - t_hat) * d_cur


        # Apply 2nd order correction.
        if (i < num_steps - 1) and (t_next > 0):
            #denoised = net(x_next, t_next, conditions, class_labels).to(torch.float64)

            denoised = net.forward(x_next, in_variables, out_variables, t_next, conditions)
   
            d_prime = (x_next - denoised) / t_next
            x_next = x_hat.squeeze(dim=1) + (t_next - t_hat) * (0.5 * d_cur + 0.5 * d_prime)


    x_next = clip_replace_constant(y_tile, x_next, out_variables)


    return x_next

def process_single_tile(
    model,
    x_tile: torch.Tensor,
    y_tile: torch.Tensor,
    in_variables: List[str],
    out_variables: List[str],
    out_list: List[str],
    in_channel: int,
    out_channel: int,
    in_transform,
    out_transform,
    device: torch.device,
    src: str,
    adj_index: int,
    coords: TileCoordinates,
    processor: "TileProcessor",
    model_type: str,
    n_preds: int,
    sigma_min: float,
    sigma_max: float,
    rho: int,
    num_steps: int

) -> Dict[str, np.ndarray]:
    """Process a single tile and return the results."""
    if model_type == "downscaling":
        # Move to device and run inference
        x_tile = x_tile.to(device)
        pred = model.forward(x_tile, in_variables, out_variables)
        pred = clip_replace_constant(y_tile, pred, out_variables)

        # Process input - extract single channel and expand
        xx = x_tile[adj_index]
        temp = xx[in_channel]
        temp = temp.repeat(len(out_list), 1, 1)
        img = in_transform(temp)[out_channel].detach().cpu().numpy()

        # Process prediction
        ppred = out_transform(pred.squeeze(0))
        ppred = ppred[out_channel].detach().cpu().numpy()

        # Process ground truth
        yy = out_transform(y_tile[adj_index])
        yy = yy[out_channel].detach().cpu().numpy()


    elif model_type == "edm":
        x_tile = x_tile.to(device, non_blocking=True)


        # Pick latents and labels.
        batch_seeds = torch.tensor([0], device=device)
        rnd = StackedRandomGenerator(device, batch_seeds)
        ppred_list = []
        for i in range(n_preds):
            latents = rnd.randn([y_tile.size(dim=0),y_tile.size(dim=1),y_tile.shape[-2],y_tile.shape[-1]], device=device)


            samples = edm_sampler(model, latents, x_tile, y_tile, in_variables,out_variables,sigma_min=sigma_min,sigma_max=sigma_max,num_steps=num_steps,rho=rho)	  

            samples = torch.squeeze(samples,dim=1)
#            ppred = samples.detach().cpu().numpy()
            ppred_list.append(samples)


        #select in_channel for visualization
        img = x_tile[:,:,in_channel,:,:]     #dimension is now: history,1,H,W

        img = in_transform(img)

  
        #select out_channel for visualization 
        yy = y_tile[:,out_channel:(out_channel+1),:,:]
        
        yy = out_transform(yy)

        img = img.detach().cpu().numpy()

        yy = yy.detach().cpu().numpy()
    # Apply flips if needed


    print("flip?",should_flip_image(src),flush=True)

    if should_flip_image(src):
        if model_type == "edm":
            for i in range(len(ppred_list)):
#                ppred_list[i] = ppred_list[i][:,::-1,:]
                ppred_list[i] = torch.flip(ppred_list[i], dims=[1]) 

            ppred = torch.stack(ppred_list)
            img = img[:,:,::-1,:]
            yy = yy[:,:,::-1,:]
        else:
            ppred = np.flip(ppred, 0)
            img = np.flip(img, 0)
            yy = np.flip(yy, 0)

        # Adjust coordinates for flipped images
        coords = adjust_coords_for_flip(coords, processor)

    else:
       ppred = ppred.unsqueeze(dim=1)
 
    print("out_channel",out_channel,"ppred.shape",ppred.shape,"img.shape",img.shape,"yy.shape",yy.shape,flush=True)


    #select ppred out_channel for visualization
    ppred = ppred[:,out_channel,:,:]

    ppred = out_transform(ppred)
    ppred = ppred.detach().cpu().numpy()


    return {"input": img, "prediction": ppred, "ground_truth": yy, "coords": coords}


def adjust_coords_for_flip(
    coords: TileCoordinates, processor: "TileProcessor"
) -> TileCoordinates:
    """Adjust coordinates after vertical image flip."""
    # Adjust input tile extraction coordinates after flip
    # Calculate flipped y-coordinates for tile extraction
    tile_height_with_overlap = processor.yinp // processor.div + (
        processor.top + processor.bottom
    )
    yi2tp = tile_height_with_overlap - coords.yi1t
    yi1tp = tile_height_with_overlap - coords.yi2t
    coords.yi1t = yi1tp
    coords.yi2t = yi2tp

    # Calculate flipped y-coordinates for result placement
    yi2rp = processor.yinp - coords.yi1r
    yi1rp = processor.yinp - coords.yi2r
    coords.yi1r = yi1rp
    coords.yi2r = yi2rp

    # Adjust output tile extraction coordinates after flip
    output_tile_height_with_overlap = (
        processor.yout // processor.div
        + (processor.top + processor.bottom) * processor.vmul
    )
    yo2tp = output_tile_height_with_overlap - coords.yo1t
    yo1tp = output_tile_height_with_overlap - coords.yo2t
    coords.yo1t = yo1tp
    coords.yo2t = yo2tp

    yo2rp = processor.yout - coords.yo1r
    yo1rp = processor.yout - coords.yo2r
    coords.yo1r = yo1rp
    coords.yo2r = yo2rp

    return coords


def stitch_tiles(
    tiles: List[Dict[str, Any]], processor: TileProcessor, has_ground_truth: bool, model_type: str, n_preds: int, n_conditions: int
) -> Dict[str, np.ndarray]:
    """Stitch tiles together into complete images.

    Reconstructs full image from processed tiles, handling overlap regions.
    """
    # Initialize output arrays
    if model_type == "downscaling":
        inputs = np.zeros((processor.yinp, processor.xinp), dtype=np.float32)
        preds = np.zeros((processor.yout, processor.xout), dtype=np.float32)
    elif model_type == "edm":
        inputs = np.zeros((n_conditions, processor.yinp, processor.xinp), dtype=np.float32)
        preds = np.zeros((n_preds, processor.yout, processor.xout), dtype=np.float32)
    groundtruths = None

    if has_ground_truth:
        groundtruths = np.zeros((processor.yout, processor.xout), dtype=np.float32)

    # Place each tile in the correct position
    for tile_data in tiles:
        coords = tile_data["coords"]

        # Place input
        if model_type == "downscaling":
            inputs[coords.yi1r : coords.yi2r, coords.xi1r : coords.xi2r] = tile_data[
                "input"
            ][coords.yi1t : coords.yi2t, coords.xi1t : coords.xi2t]
            preds[coords.yo1r : coords.yo2r, coords.xo1r : coords.xo2r] = tile_data[
                "prediction"
            ][coords.yo1t : coords.yo2t, coords.xo1t : coords.xo2t]
        elif model_type == "edm":
            inputs[:, coords.yi1r : coords.yi2r, coords.xi1r : coords.xi2r] = tile_data[
                "input"
            ][:, coords.yi1t : coords.yi2t, coords.xi1t : coords.xi2t]
            preds[:, coords.yo1r : coords.yo2r, coords.xo1r : coords.xo2r] = tile_data[
                "prediction"
            ][:, coords.yo1t : coords.yo2t, coords.xo1t : coords.xo2t]

        # Place ground truth if available
        if has_ground_truth and groundtruths is not None:
            groundtruths[coords.yo1r : coords.yo2r, coords.xo1r : coords.xo2r] = (
                tile_data["ground_truth"][
                    coords.yo1t : coords.yo2t, coords.xo1t : coords.xo2t
                ]
            )

    return {"input": inputs, "prediction": preds, "ground_truth": groundtruths}


def save_visualization(
    images: Dict[str, np.ndarray], config: VisualizationConfig, rank: int = 0, model_type: str = "downscaling", n_preds: int = 3, variable: str = "total_precipitation_24hr", n_conditions: int = 2, index: int=0
) -> None:
    """Save visualization images and numpy arrays.

    Only rank 0 saves to avoid file conflicts.
    """
    if rank != 0:
        return  # Only rank 0 saves files

    # Calculate min/max for consistent colormap scaling
    if model_type == "downscaling":
        img_min = np.min(images["input"])
        img_max = np.max(images["input"])

        plt.figure(
            figsize=(
                images["input"].shape[1] / config.figure_dpi,
                images["input"].shape[0] / config.figure_dpi,
            )
        )
        plt.imshow(images["input"], cmap=config.colormap, vmin=img_min, vmax=img_max)
        plt.show()
        plt.savefig("0_input.png")
        plt.close()

        plt.figure(
            figsize=(
                images["prediction"].shape[1] / config.figure_dpi,
                images["prediction"].shape[0] / config.figure_dpi,
            )
        )
        plt.imshow(images["prediction"], cmap=config.colormap, vmin=img_min, vmax=img_max)
        plt.show()
        plt.savefig("0_prediction.png")
        plt.close()

    elif model_type == "edm":
        for i in range(n_conditions):
            img_min = np.min(images["input"][i])
            img_max = np.max(images["input"][i])
            fig = plt.figure(
                figsize=(
                    images["input"][i].shape[1] / config.figure_dpi,
                    images["input"][i].shape[0] / config.figure_dpi,
                ),
                dpi = config.figure_dpi
            )
            ax = fig.add_axes([0,0,1,1])
            ax.axis("off")
            ax.imshow(images["input"][i], cmap=config.colormap, vmin=img_min, vmax=img_max)
            plt.savefig("GPU"+str(torch.distributed.get_rank())+"step_"+str(index)+"_input_"+str(i)+"_"+variable+".png")
            plt.close(fig)

        for i in range(n_preds):
            #img_min = np.min(images["prediction"][i])
            #img_max = np.max(images["prediction"][i])
            img_min = np.min(images["ground_truth"])
            img_max = np.max(images["ground_truth"])

            fig = plt.figure(
                figsize=(
                    images["prediction"][i].shape[1] / config.figure_dpi,
                    images["prediction"][i].shape[0] / config.figure_dpi,
                ),
                dpi  = config.figure_dpi
            )
            ax = fig.add_axes([0,0,1,1])
            ax.axis("off")

            ax.imshow(images["prediction"][i], cmap=config.colormap, vmin=img_min, vmax=img_max)
            plt.savefig("GPU"+str(torch.distributed.get_rank())+"step_"+str(index)+"_prediction_"+variable+"_sample_"+str(i)+".png")
            plt.close(fig)

    # Save prediction

    if config.save_numpy:
        np.save("0_preds.npy", images["prediction"])

    # Save ground truth if available
    if images["ground_truth"] is not None:
        img_min = np.min(images["ground_truth"])
        img_max = np.max(images["ground_truth"])
        fig = plt.figure(
            figsize=(
                images["ground_truth"].shape[1] / config.figure_dpi,
                images["ground_truth"].shape[0] / config.figure_dpi,
            ),
            dpi = config.figure_dpi
        )
        ax = fig.add_axes([0,0,1,1])
        ax.axis("off")

        ax.imshow(images["ground_truth"], cmap=config.colormap, vmin=img_min, vmax=img_max)
        plt.savefig("GPU"+str(torch.distributed.get_rank())+"step_"+str(index)+"_truth_"+variable+".png")
        plt.close(fig)

        if config.save_numpy:
            np.save("0_truth.npy", images["ground_truth"])


def compute_metrics(
    prediction: np.ndarray, ground_truth: np.ndarray
) -> Dict[str, float]:
    """Compute evaluation metrics between prediction and ground truth."""
    if ground_truth is None:
        return {}

    # Ensure same shape
    if ground_truth.shape != prediction.shape:
        min_h = min(ground_truth.shape[0], prediction.shape[0])
        min_w = min(ground_truth.shape[1], prediction.shape[1])
        ground_truth = ground_truth[:min_h, :min_w]
        prediction = prediction[:min_h, :min_w]

    data_range = ground_truth.max() - ground_truth.min()

    metrics = {
        "psnr": peak_signal_noise_ratio(
            ground_truth, prediction, data_range=data_range
        ),
        "ssim": structural_similarity(ground_truth, prediction, data_range=data_range),
    }

    return metrics




def autoregressive(
    mm,
    dm,
    dm_vis,
    out_list,
    in_transform,
    out_transform,
    variable,
    src,
    device,
    div,
    overlap,
    index=0,
    start_idx = 0,
    window = 1,
    prev_out = None,
    tensor_par_size=1,
    tensor_par_group=None,
    model_type = "edm",
    n_preds = 3,
    n_conditions = 2,
    sigma_min = 0.002,
    sigma_max = 80,
    rho = 7,
    num_steps= 18,
    config: Optional[VisualizationConfig] = None,
):
    """Main visualization function with tiling support."""
    if config is None:
        config = VisualizationConfig()
        config.figure_dpi = 1
        config.save_numpy = False
        #config.compute_metrics = False
    
    # Setup visualization parameters
    lat, lon = dm.get_lat_lon()
    extent = [
        lon.min(),
        lon.max(),
        lat.min(),
        lat.max(),
    ]  # Geographic extent for plotting
    out_channel = dm.out_vars.index(variable)  # Index of variable in output channels
    in_channel = dm.in_vars.index(variable)  # Index of variable in input channels

    # Calculate image dimensions based on data and model configuration
    yout = len(lat)  # Output height from latitude points
    xout = len(lon)  # Output width from longitude points

    ## When input and output directories are same, we need to scale output dimensions
    #if dm.inp_root_dir == dm.out_root_dir:
    #    yout = yout * mm.superres_mag
    #    xout = xout * mm.superres_mag

    ## Input dimensions are always lower resolution
    #yinp = yout // mm.superres_mag  # Input height
    #xinp = xout // mm.superres_mag  # Input width
    yinp = yout
    xinp = xout

    # Initialize tile processor
    #processor = TileProcessor(div, overlap, (yinp, xinp), (yout, xout), mm.superres_mag)
    processor = TileProcessor(div, overlap, (yinp, xinp), (yout, xout), 1)

    # Load test sample
    x, y, adj_index, (in_variables, out_variables) = load_test_sample(dm_vis, index)

    if dist.get_rank()==0:
        print("index is ",index,"window",window,"x.shape",x.shape,"y.shape",y.shape,"in_channel",in_channel,"out_channel",out_channel,"(prev_out is None)",(prev_out is None),flush=True) 


    if index == (start_idx+window):
        print("start replacing prev_out[1].shape",prev_out[1].shape,flush=True)
        if should_flip_image(src):
            temp = np.flip(prev_out[1],0).copy()
            print("after np.flip shape",temp.shape,flush=True)
        else:
            temp = prev_out[1].copy()

        x[:,1,in_channel,:,:]= torch.from_numpy(temp).detach()      

    elif index > (start_idx+window):
        print("start replacing prev_out[0].shape",prev_out[0].shape,"prev_out[1].shape",prev_out[1].shape,flush=True)
        if should_flip_image(src):
            temp0 = prev_out[0].copy()
            temp1 = np.flip(prev_out[1],0).copy()
            print("only flip temp1 np.flip shape",temp1.shape,flush=True)
        else:
            temp0 = prev_out[0].copy()
            temp1 = prev_out[1].copy()

        x[:,0,in_channel,:,:]= torch.from_numpy(temp0).detach()      
        x[:,1,in_channel,:,:]= torch.from_numpy(temp1).detach()      


    if dist.get_rank()==0:
        print("torch.min(x[:,0,in_channel,:,:])",torch.min(x[:,0,in_channel,:,:]),"torch.max(x[:,0,in_channel,:,:])",torch.max(x[:,0,in_channel,:,:]),"torch.min(x[:,1,in_channel,:,:])",torch.min(x[:,1,in_channel,:,:]),"torch.max(x[:,1,in_channel,:,:])",torch.max(x[:,1,in_channel,:,:]),"torch.min(y[:,out_channel,:,:])",torch.min(y[:,out_channel,:,:]),"torch.max(y[:,out_channel,:,:])",torch.max(y[:,out_channel,:,:]),flush=True)



    # Process tiles in a grid pattern
    tiles = []
    for vindex in range(div):  # Vertical tile index
        for hindex in range(div):  # Horizontal tile index
            # Get tile coordinates with overlap handling
            coords = processor.get_tile_coordinates(hindex, vindex)

            # Extract tile data from full tensors
            # x_tile: [batch, channels, height, width] for input
            x_tile = x[:, :, coords.yi1 : coords.yi2, coords.xi1 : coords.xi2]
            x_tile = torch.squeeze(x_tile, dim = 2)
            # y_tile: Ground truth at higher resolution
            y_tile = y[:, :, coords.yo1 : coords.yo2, coords.xo1 : coords.xo2]



            # Process tile
            tile_result = process_single_tile(
                mm,
                x_tile,
                y_tile,
                in_variables,
                out_variables,
                out_list,
                in_channel,
                out_channel,
                in_transform,
                out_transform,
                device,
                src,
                adj_index,
                coords,
                processor,
                model_type,
                n_preds,
                sigma_min,
                sigma_max,
                rho,
                num_steps

            )
   

            tiles.append(tile_result)

            if config.verbose:
                logger.info(f"Processed tile {vindex},{hindex}")

    # Stitch processed tiles back into full images
    # Ground truth exists when input and output directories differ
    if model_type == "edm":
        has_ground_truth = True
    else:
        has_ground_truth = dm.inp_root_dir != dm.out_root_dir
    images = stitch_tiles(tiles, processor, has_ground_truth, model_type, n_preds, n_conditions)

    # Log information
    if dist.get_rank() == 0:
        logger.info(
            f"Input shape: {images['input'].shape}, "
            f"range: [{images['input'].min():.4f}, {images['input'].max():.4f}]"
        )
        logger.info(
            f"Prediction shape: {images['prediction'].shape}, "
            f"range: [{images['prediction'].min():.4f}, {images['prediction'].max():.4f}]"
        )

    # Save visualizations
    save_visualization(images, config, dist.get_rank(), model_type, n_preds, variable, n_conditions,index)

    # Compute metrics if requested
    if config.compute_metrics and has_ground_truth:
        if model_type == "downscaling":
            metrics = compute_metrics(images["prediction"], images["ground_truth"])
            if dist.get_rank() == 0:
                logger.info(
                    f"Metrics - PSNR: {metrics['psnr']:.4f}, SSIM: {metrics['ssim']:.4f}"
                )
                print(
                    f"Goodness of fit: PSNR {metrics['psnr']:.6f}, SSIM {metrics['ssim']:.6f}"
                )
        elif model_type == "edm":
            for i in range(n_preds):
                metrics = compute_metrics(images["prediction"][i], images["ground_truth"])
                if dist.get_rank() == 0:
                    logger.info(
                        f"Metrics - PSNR: {metrics['psnr']:.4f}, SSIM: {metrics['ssim']:.4f}"
                    )
                    print(
                        f"Goodness of fit: PSNR {metrics['psnr']:.6f}, SSIM {metrics['ssim']:.6f}"
                    )

    # Print shape info for backward compatibility with original code
    if dist.get_rank() == 0:
        if model_type == "downscaling":
            print(
                f"img.shape {images['input'].shape}, min {images['input'].min()}, max {images['input'].max()}"
            )
            print(
                f"ppred.shape {images['prediction'].shape}, min {images['prediction'].min()}, max {images['prediction'].max()}"
            )
        elif model_type == "edm":
            for i in range(n_preds):
                print(
                    f"img.shape {images['input'].shape}, min {images['input'].min()}, max {images['input'].max()}"
                )
                print(
                    f"ppred.shape {images['prediction'][i].shape}, min {images['prediction'][i].min()}, max {images['prediction'][i].max()}"
                )

    if index == start_idx:
        return [None,images["prediction"][0]]  # Returns None to match original API
    else:
        return [x[0,1,in_channel,:,:].numpy(),images["prediction"][0]]




def visualize_at_index_edm(
    mm,
    dm,
    dm_vis,
    out_list,
    in_transform,
    out_transform,
    variable,
    src,
    device,
    div,
    overlap,
    index=0,
    tensor_par_size=1,
    tensor_par_group=None,
    model_type = "edm",
    n_preds = 3,
    n_conditions = 2,
    sigma_min = 0.002,
    sigma_max = 80,
    rho = 7,
    num_steps= 18,
    config: Optional[VisualizationConfig] = None,
):
    """Main visualization function with tiling support."""
    if config is None:
        config = VisualizationConfig()
        config.figure_dpi = 1
        config.save_numpy = False
        #config.compute_metrics = False
    
    # Setup visualization parameters
    lat, lon = dm.get_lat_lon()
    extent = [
        lon.min(),
        lon.max(),
        lat.min(),
        lat.max(),
    ]  # Geographic extent for plotting
    out_channel = dm.out_vars.index(variable)  # Index of variable in output channels
    in_channel = dm.in_vars.index(variable)  # Index of variable in input channels

    # Calculate image dimensions based on data and model configuration
    yout = len(lat)  # Output height from latitude points
    xout = len(lon)  # Output width from longitude points

    ## When input and output directories are same, we need to scale output dimensions
    #if dm.inp_root_dir == dm.out_root_dir:
    #    yout = yout * mm.superres_mag
    #    xout = xout * mm.superres_mag

    ## Input dimensions are always lower resolution
    #yinp = yout // mm.superres_mag  # Input height
    #xinp = xout // mm.superres_mag  # Input width
    yinp = yout
    xinp = xout

    # Initialize tile processor
    #processor = TileProcessor(div, overlap, (yinp, xinp), (yout, xout), mm.superres_mag)
    processor = TileProcessor(div, overlap, (yinp, xinp), (yout, xout), 1)

    # Load test sample
    x, y, adj_index, (in_variables, out_variables) = load_test_sample(dm_vis, index)

    # Process tiles in a grid pattern
    tiles = []
    for vindex in range(div):  # Vertical tile index
        for hindex in range(div):  # Horizontal tile index
            # Get tile coordinates with overlap handling
            coords = processor.get_tile_coordinates(hindex, vindex)

            # Extract tile data from full tensors
            # x_tile: [batch, channels, height, width] for input
            x_tile = x[:, :, coords.yi1 : coords.yi2, coords.xi1 : coords.xi2]
            x_tile = torch.squeeze(x_tile, dim = 2)
            # y_tile: Ground truth at higher resolution
            y_tile = y[:, :, coords.yo1 : coords.yo2, coords.xo1 : coords.xo2]



            # Process tile
            tile_result = process_single_tile(
                mm,
                x_tile,
                y_tile,
                in_variables,
                out_variables,
                out_list,
                in_channel,
                out_channel,
                in_transform,
                out_transform,
                device,
                src,
                adj_index,
                coords,
                processor,
                model_type,
                n_preds,
                sigma_min,
                sigma_max,
                rho,
                num_steps

            )
   

            tiles.append(tile_result)

            if config.verbose:
                logger.info(f"Processed tile {vindex},{hindex}")

    # Stitch processed tiles back into full images
    # Ground truth exists when input and output directories differ
    if model_type == "edm":
        has_ground_truth = True
    else:
        has_ground_truth = dm.inp_root_dir != dm.out_root_dir
    images = stitch_tiles(tiles, processor, has_ground_truth, model_type, n_preds, n_conditions)

    # Log information
    if dist.get_rank() == 0:
        logger.info(
            f"Input shape: {images['input'].shape}, "
            f"range: [{images['input'].min():.4f}, {images['input'].max():.4f}]"
        )
        logger.info(
            f"Prediction shape: {images['prediction'].shape}, "
            f"range: [{images['prediction'].min():.4f}, {images['prediction'].max():.4f}]"
        )

    # Save visualizations
    save_visualization(images, config, dist.get_rank(), model_type, n_preds, variable, n_conditions,index)

    # Compute metrics if requested
    if config.compute_metrics and has_ground_truth:
        if model_type == "downscaling":
            metrics = compute_metrics(images["prediction"], images["ground_truth"])
            if dist.get_rank() == 0:
                logger.info(
                    f"Metrics - PSNR: {metrics['psnr']:.4f}, SSIM: {metrics['ssim']:.4f}"
                )
                print(
                    f"Goodness of fit: PSNR {metrics['psnr']:.6f}, SSIM {metrics['ssim']:.6f}"
                )
        elif model_type == "edm":
            for i in range(n_preds):
                metrics = compute_metrics(images["prediction"][i], images["ground_truth"])
                if dist.get_rank() == 0:
                    logger.info(
                        f"Metrics - PSNR: {metrics['psnr']:.4f}, SSIM: {metrics['ssim']:.4f}"
                    )
                    print(
                        f"Goodness of fit: PSNR {metrics['psnr']:.6f}, SSIM {metrics['ssim']:.6f}"
                    )

    # Print shape info for backward compatibility with original code
    if dist.get_rank() == 0:
        if model_type == "downscaling":
            print(
                f"img.shape {images['input'].shape}, min {images['input'].min()}, max {images['input'].max()}"
            )
            print(
                f"ppred.shape {images['prediction'].shape}, min {images['prediction'].min()}, max {images['prediction'].max()}"
            )
        elif model_type == "edm":
            for i in range(n_preds):
                print(
                    f"img.shape {images['input'].shape}, min {images['input'].min()}, max {images['input'].max()}"
                )
                print(
                    f"ppred.shape {images['prediction'][i].shape}, min {images['prediction'][i].min()}, max {images['prediction'][i].max()}"
                )

    return None  # Returns None to match original API


# Backward compatibility functions - maintain API compatibility with original code
def visualize_sample(img, extent, title, vmin=-1, vmax=-1):
    """Legacy visualization function for single sample."""
    fig, ax = plt.subplots()
    ax.set_title(title)
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")

    cmap = plt.cm.coolwarm
    cmap.set_bad("black", 1)

    if vmin != -1 and vmax != -1:
        im = ax.imshow(img, extent=extent, cmap=cmap, vmin=vmin, vmax=vmax)
    else:
        im = ax.imshow(img, extent=extent, cmap=cmap)

    plt.colorbar(im, ax=ax)
    plt.tight_layout()
    return fig


def visualize_mean_bias(dm, mm, out_transform, variable, src):
    """Visualize mean bias between predictions and observations."""
    from tqdm import tqdm

    lat, lon = dm.get_lat_lon()
    extent = [lon.min(), lon.max(), lat.min(), lat.max()]
    channel = dm.out_vars.index(variable)

    if src == "era5":
        variable_with_units = f"{variable} ({ERA5_VAR_TO_UNIT[variable]})"
    elif src == "cmip6":
        variable_with_units = f"{variable} ({CMIP6_VAR_TO_UNIT[variable]})"
    elif src == "prism":
        variable_with_units = f"Daily Max Temperature (C)"
    else:
        raise NotImplementedError(f"{src} is not a supported source")

    all_biases = []
    for batch in tqdm(dm.test_dataloader()):
        x, y = batch[:2]
        x = x.to(mm.device)
        y = y.to(mm.device)
        pred = mm.forward(x)
        pred = out_transform(pred)[:, channel].detach().cpu().numpy()
        obs = out_transform(y)[:, channel].detach().cpu().numpy()
        bias = pred - obs
        all_biases.append(bias)

    fig, ax = plt.subplots()
    all_biases = np.concatenate(all_biases)
    mean_bias = np.mean(all_biases, axis=0)

    if src == "era5":
        mean_bias = np.flip(mean_bias, 0)

    ax.imshow(mean_bias, cmap=plt.cm.coolwarm, extent=extent)
    ax.set_title(f"Mean Bias: {variable_with_units}")

    cax = fig.add_axes(
        [
            ax.get_position().x1 + 0.02,
            ax.get_position().y0,
            0.02,
            ax.get_position().y1 - ax.get_position().y0,
        ]
    )
    fig.colorbar(ax.get_images()[0], cax=cax)
    plt.show()


# based on https://github.com/oliverangelil/rankhistogram/tree/master
def rank_histogram(obs, ensemble, channel):
    """Create rank histogram for ensemble predictions."""
    obs = obs.numpy()[:, channel]
    ensemble = ensemble.numpy()[:, :, channel]
    combined = np.vstack((obs[np.newaxis], ensemble))
    ranks = np.apply_along_axis(lambda x: rankdata(x, method="min"), 0, combined)
    ties = np.sum(ranks[0] == ranks[1:], axis=0)
    ranks = ranks[0]
    tie = np.unique(ties)

    for i in range(1, len(tie)):
        idx = ranks[ties == tie[i]]
        ranks[ties == tie[i]] = [
            np.random.randint(idx[j], idx[j] + tie[i] + 1, tie[i])[0]
            for j in range(len(idx))
        ]

    hist = np.histogram(
        ranks, bins=np.linspace(0.5, combined.shape[0] + 0.5, combined.shape[0] + 1)
    )
    plt.bar(range(1, ensemble.shape[0] + 2), hist[0])
    plt.show()
