"""
ECG Image Wrinkles and Creases Effects
========================================

This module provides functions to apply realistic wrinkles and creases effects to ECG images
using OpenCV. It simulates paper degradation effects commonly seen in scanned medical documents.

The module implements:
- Image quilting for wrinkle texture synthesis
- Crease line generation with configurable angles and density
- Photoshop-like overlay blending modes

Author: Extracted from ECG-Digitiser project
"""

import cv2
import numpy as np
import random
from skimage import util
from PIL import Image
import heapq
import os


def randomPatch(texture, block_size):
    """
    Select a random patch of specified block size from the texture image.

    Args:
        texture (numpy.ndarray): Source texture image (H x W x C)
        block_size (int): Size of the square block to extract

    Returns:
        numpy.ndarray: Random patch from texture of size (block_size x block_size x C)
    """
    h, w, _ = texture.shape
    # Choose a random i and j to sample block from
    i = random.randint(0, h - block_size - 1)
    j = random.randint(0, w - block_size - 1)
    return texture[i:i+block_size, j:j+block_size]


def L2OverlapDiff(patch, block_size, overlap, res, y, x):
    """
    Calculate the L2 (squared) overlap difference between a patch and the result image.

    This function computes the error between the overlapping regions of a candidate patch
    and the already quilted result image. It checks left, top, and corner overlaps.

    Args:
        patch (numpy.ndarray): Candidate patch to evaluate
        block_size (int): Size of the block
        overlap (int): Width/height of the overlap region
        res (numpy.ndarray): Current quilted result image
        y (int): Y coordinate where patch would be placed
        x (int): X coordinate where patch would be placed

    Returns:
        float: Sum of squared differences in overlapping regions
    """
    error = 0

    # Left overlap
    if x > 0:
        left = patch[:, :overlap] - res[y:y+block_size, x:x+overlap]
        error += np.sum(left**2)

    # Top overlap
    if y > 0:
        up = patch[:overlap, :] - res[y:y+overlap, x:x+block_size]
        error += np.sum(up**2)

    # Corner overlap (counted twice, so subtract it once)
    if x > 0 and y > 0:
        corner = patch[:overlap, :overlap] - res[y:y+overlap, x:x+overlap]
        error -= np.sum(corner**2)

    return error


def randomBestPatch(texture, block_size, overlap, res, y, x):
    """
    Find the patch from texture that gives the least overlap difference.

    Searches through all possible patches in the texture and selects the one
    with minimum L2 overlap error with the existing quilted result.

    Args:
        texture (numpy.ndarray): Source texture image
        block_size (int): Size of the square block
        overlap (int): Width/height of overlap region
        res (numpy.ndarray): Current quilted result image
        y (int): Y coordinate for patch placement
        x (int): X coordinate for patch placement

    Returns:
        numpy.ndarray: Best matching patch from texture
    """
    h, w, _ = texture.shape
    errors = np.zeros((h - block_size, w - block_size))

    # Traverse through each block and calculate the overlap difference
    for i in range(h - block_size):
        for j in range(w - block_size):
            patch = texture[i:i+block_size, j:j+block_size]
            e = L2OverlapDiff(patch, block_size, overlap, res, y, x)
            errors[i, j] = e

    # Find block with minimum error
    i, j = np.unravel_index(np.argmin(errors), errors.shape)
    return texture[i:i+block_size, j:j+block_size]


def minCutPath(errors):
    """
    Find the minimum cost path through an error matrix using Dijkstra's algorithm.

    This implements a vertical minimum cut to create seamless blending between patches.

    Args:
        errors (numpy.ndarray): 2D array of error values (H x W)

    Returns:
        list: Path of column indices that represents the minimum cost vertical path
    """
    # Dijkstra's algorithm for vertical minimum cut
    pq = [(error, [i]) for i, error in enumerate(errors[0])]
    heapq.heapify(pq)

    h, w = errors.shape
    seen = set()

    while pq:
        error, path = heapq.heappop(pq)
        curDepth = len(path)
        curIndex = path[-1]

        if curDepth == h:
            return path

        for delta in -1, 0, 1:
            nextIndex = curIndex + delta

            if 0 <= nextIndex < w:
                if (curDepth, nextIndex) not in seen:
                    cumError = error + errors[curDepth, nextIndex]
                    heapq.heappush(pq, (cumError, path + [nextIndex]))
                    seen.add((curDepth, nextIndex))


def minCutPatch(patch, block_size, overlap, res, y, x):
    """
    Apply minimum cut blending to seamlessly merge a patch with the result image.

    Finds the optimal seam along overlapping regions and blends the patch with
    existing content for seamless quilting.

    Args:
        patch (numpy.ndarray): Patch to blend
        block_size (int): Size of the block
        overlap (int): Width/height of overlap region
        res (numpy.ndarray): Current quilted result image
        y (int): Y coordinate for patch placement
        x (int): X coordinate for patch placement

    Returns:
        numpy.ndarray: Blended patch with minimum cut applied
    """
    patch = patch.copy()
    dy, dx, _ = patch.shape
    minCut = np.zeros_like(patch, dtype=bool)

    # Left overlap minimum cut
    if x > 0:
        left = patch[:, :overlap] - res[y:y+dy, x:x+overlap]
        leftL2 = np.sum(left**2, axis=2)
        for i, j in enumerate(minCutPath(leftL2)):
            minCut[i, :j] = True

    # Top overlap minimum cut
    if y > 0:
        up = patch[:overlap, :] - res[y:y+overlap, x:x+dx]
        upL2 = np.sum(up**2, axis=2)
        for j, i in enumerate(minCutPath(upL2.T)):
            minCut[:i, j] = True

    # Copy from result where minimum cut indicates
    np.copyto(patch, res[y:y+dy, x:x+dx], where=minCut)

    return patch


def quilt(image_path, block_size, num_block, mode='Cut', sequence=False):
    """
    Generate a quilted texture image using image quilting algorithm.

    Image quilting is a texture synthesis technique that stitches together patches
    from a source texture with minimal visible seams using minimum cut paths.

    Args:
        image_path (str): Path to source texture image
        block_size (int): Size of square blocks to use for quilting
        num_block (tuple): Number of blocks (height, width) in output image
        mode (str, optional): Quilting mode (default: 'Cut')
        sequence (bool, optional): Unused parameter (default: False)

    Returns:
        numpy.ndarray: Quilted texture image (uint8)

    Example:
        >>> wrinkle_img = quilt('wrinkle_texture.jpg', 250, (1, 1), 'Cut')
    """
    texture = Image.open(image_path)
    texture = util.img_as_float(texture)
    overlap = block_size // 6
    num_blockHigh, num_blockWide = num_block

    h = (num_blockHigh * block_size) - (num_blockHigh - 1) * overlap
    w = (num_blockWide * block_size) - (num_blockWide - 1) * overlap

    res = np.zeros((h, w, texture.shape[2]))

    # Loop to find random best patch that has minimum cut
    for i in range(num_blockHigh):
        for j in range(num_blockWide):
            y = i * (block_size - overlap)
            x = j * (block_size - overlap)
            patch = randomBestPatch(texture, block_size, overlap, res, y, x)
            patch = minCutPatch(patch, block_size, overlap, res, y, x)
            res[y:y+block_size, x:x+block_size] = patch

    image = (res * 255).astype(np.uint8)
    return image


def getCoords(angle, n, hh, ww):
    """
    Compute start and end coordinates for crease lines at a given angle.

    Generates evenly spaced lines across the image at the specified angle.
    Handles special cases for 0, 90, and 180 degree angles.

    Args:
        angle (int): Angle of crease lines in degrees (0-180)
        n (int): Number of crease lines to generate
        hh (int): Height of the image
        ww (int): Width of the image

    Returns:
        tuple: Two lists (coords1, coords2) where:
            - coords1: List of [x, y] start points for each line
            - coords2: List of [x, y] end points for each line

    Example:
        >>> coords1, coords2 = getCoords(45, 3, 800, 600)
        >>> # Returns 3 diagonal lines at 45 degrees
    """
    # Case when number of creases is 0
    if n == 0:
        return [[]], [[]]

    # Gap needed between lines
    gap = int((hh + ww) / (n + 1))

    # coords1: starting points, coords2: ending points
    coords1 = []
    coords2 = []

    # Handle different angle cases
    if angle < 90 and angle != 0:
        # Lines from left/bottom moving right/up
        yc = 0
        xc = 0
        flag = 0
        for i in range(n):
            if (xc + gap) < ww:
                xc = xc + gap
            else:
                if flag == 0:
                    yc = xc + gap - ww
                    xc = ww
                    flag = 1
                else:
                    yc = yc + gap
                    xc = ww
            coord = [int(xc), int(yc)]
            coords1.append(coord)

    elif angle == 90:
        # Vertical lines
        yc = 0
        xc = 0
        gap = ww / (n + 1)
        for i in range(n):
            xc = xc + gap
            coord = [int(xc), int(yc)]
            coords1.append(coord)

    elif angle == 180 or angle == 0:
        # Horizontal lines
        gap = hh / (n + 1)
        xc = 0
        yc = 0
        for i in range(n):
            yc = yc + gap
            coord = [int(xc), int(yc)]
            coords1.append(coord)

    else:  # angle > 90
        # Lines from right/bottom moving left/up
        xc = 0
        yc = hh
        flag = 0
        for i in range(n):
            if (xc + gap) < ww:
                xc = xc + gap
            else:
                if flag == 0:
                    yc = (yc - (xc + gap - hh))
                    xc = ww
                    flag = 1
                else:
                    yc = yc - gap
                    xc = ww
            coord = [int(xc), int(yc)]
            coords1.append(coord)

    # Compute end points from slope
    for i in range(len(coords1)):
        x = coords1[i][0]
        y = coords1[i][1]
        m = np.tan((180 - angle) * np.pi / 180)
        c = int(y - m * x)

        if angle > 90:
            if c < 0:
                yc = 0
                xc = int(-c / m)
            else:
                xc = ww
                yc = int(m * xc + c)
        elif angle == 90:
            yc = hh
            xc = int((i + 1) * (ww / (n + 1)))
        elif angle == 180 or angle == 0:
            yc = int((i + 1) * (hh / (n + 1)))
            xc = ww
        else:
            if c > hh:
                yc = hh
                xc = int((yc - c) / m)
            else:
                xc = 0
                yc = c
        coord = [int(xc), int(yc)]
        coords2.append(coord)

    return coords1, coords2


def apply_wrinkles_and_creases(input_image_path, output_image_path,
                                wrinkles_texture_dir=None,
                                apply_wrinkles=False,
                                apply_creases=False,
                                crease_angle=0,
                                num_creases_vertically=3,
                                num_creases_horizontally=2):
    """
    Apply realistic wrinkles and creases effects to an ECG image.

    This is the main function that combines wrinkle texture synthesis and crease
    line generation to simulate paper degradation effects on medical document images.

    Wrinkles Effect:
        - Uses image quilting to generate wrinkle texture from source images
        - Applies Photoshop-like overlay blend mode for realistic integration
        - Simulates paper texture variations

    Creases Effect:
        - Draws multiple parallel lines with gradient intensity
        - Applies Gaussian blur to simulate paper fold shadows
        - Supports configurable angles and density

    Args:
        input_image_path (str): Path to input ECG image
        output_image_path (str): Path to save the output image
        wrinkles_texture_dir (str, optional): Directory containing wrinkle texture images.
            Required if apply_wrinkles=True. Default: None
        apply_wrinkles (bool, optional): Whether to apply wrinkles effect. Default: False
        apply_creases (bool, optional): Whether to apply creases effect. Default: False
        crease_angle (int, optional): Angle of crease lines in degrees (0-180). Default: 0
        num_creases_vertically (int, optional): Number of vertical/angled creases. Default: 3
        num_creases_horizontally (int, optional): Number of horizontal creases. Default: 2

    Returns:
        str: Path to the output image file

    Raises:
        ValueError: If apply_wrinkles=True but wrinkles_texture_dir is not provided or invalid
        FileNotFoundError: If input_image_path does not exist

    Example:
        >>> # Apply both wrinkles and creases
        >>> apply_wrinkles_and_creases(
        ...     'ecg_input.png',
        ...     'ecg_degraded.png',
        ...     wrinkles_texture_dir='wrinkles-dataset',
        ...     apply_wrinkles=True,
        ...     apply_creases=True,
        ...     crease_angle=15,
        ...     num_creases_vertically=2,
        ...     num_creases_horizontally=3
        ... )

        >>> # Apply only creases
        >>> apply_wrinkles_and_creases(
        ...     'ecg_input.png',
        ...     'ecg_creased.png',
        ...     apply_creases=True,
        ...     crease_angle=0,
        ...     num_creases_horizontally=5
        ... )
    """
    # Validation
    if not os.path.exists(input_image_path):
        raise FileNotFoundError(f"Input image not found: {input_image_path}")

    if apply_wrinkles:
        if wrinkles_texture_dir is None or not os.path.exists(wrinkles_texture_dir):
            raise ValueError(
                "wrinkles_texture_dir must be provided and exist when apply_wrinkles=True"
            )
        if not os.listdir(wrinkles_texture_dir):
            raise ValueError(f"Wrinkles texture directory is empty: {wrinkles_texture_dir}")

    # Generate wrinkles texture if needed
    if apply_wrinkles:
        wrinkle_file_name = os.path.join(
            wrinkles_texture_dir,
            random.choice(os.listdir(wrinkles_texture_dir))
        )
        wrinklesImg = quilt(wrinkle_file_name, 250, (1, 1), 'Cut')
        wrinklesImg = cv2.cvtColor(wrinklesImg, cv2.COLOR_BGR2GRAY)
        wrinklesImg = wrinklesImg.astype("float32") / 255.0

    # Load input image
    img = cv2.imread(input_image_path).astype("float32") / 255.0
    hh, ww = img.shape[:2]

    # Resize and adjust wrinkles texture
    if apply_wrinkles:
        wrinkles = cv2.resize(wrinklesImg, (ww, hh), fx=0, fy=0)
        # Shift image brightness so mean is near mid gray
        mean = np.mean(wrinkles)
        shift = mean - 0.4
        wrinkles = cv2.subtract(wrinkles, shift)

    # Apply creases effect
    if apply_creases:
        # Compute coordinates of crease lines
        coords1, coords2 = getCoords(crease_angle, num_creases_horizontally, hh, ww)
        coords3, coords4 = getCoords(90 + crease_angle, num_creases_vertically, hh, ww)

        # Initialize creases canvas
        creases = np.full((hh, ww), 1, dtype=np.float32)

        # Draw horizontal creases
        if num_creases_horizontally != 0:
            for i in range(len(coords1)):
                x1, y1 = coords1[i][0], coords1[i][1]
                x2, y2 = coords2[i][0], coords2[i][1]

                # Draw multiple parallel lines with varying intensity to create depth
                if (x1 - 10) < 0:
                    cv2.line(creases, (x1, y1), (x2, y2), 1.25, 5)
                    cv2.line(creases, (x1, y1-5), (x2, y2-5), 1.15, 5)
                    cv2.line(creases, (x1, y1+5), (x2, y2+5), 1.15, 5)
                    cv2.line(creases, (x1, y1+10), (x2, y2+10), 1.05, 5)
                    cv2.line(creases, (x1, y1-10), (x2, y2-10), 1.05, 5)
                else:
                    cv2.line(creases, (x1, y1), (x2, y2), 1.25, 5)
                    cv2.line(creases, (x1-5, y1), (x2-5, y2), 1.15, 5)
                    cv2.line(creases, (x1+5, y1), (x2+5, y2), 1.15, 5)
                    cv2.line(creases, (x1-10, y1), (x2-10, y2), 1.05, 5)
                    cv2.line(creases, (x1+10, y1), (x2+10, y2), 1.05, 5)

        # Draw vertical creases
        if num_creases_vertically != 0:
            for i in range(len(coords3)):
                x1, y1 = coords3[i][0], coords3[i][1]
                x2, y2 = coords4[i][0], coords4[i][1]

                if (x1 - 10) < 0:
                    cv2.line(creases, (x1, y1), (x2, y2), 1.25, 5)
                    cv2.line(creases, (x1, y1-5), (x2, y2-5), 1.15, 5)
                    cv2.line(creases, (x1, y1+5), (x2, y2+5), 1.15, 5)
                    cv2.line(creases, (x1, y1+10), (x2, y2+10), 1.05, 5)
                    cv2.line(creases, (x1, y1-10), (x2, y2-10), 1.05, 5)
                else:
                    cv2.line(creases, (x1, y1), (x2, y2), 1.25, 5)
                    cv2.line(creases, (x1-5, y1), (x2-5, y2), 1.15, 5)
                    cv2.line(creases, (x1+5, y1), (x2+5, y2), 1.15, 5)
                    cv2.line(creases, (x1-10, y1), (x2-10, y2), 1.05, 5)
                    cv2.line(creases, (x1+10, y1), (x2+10, y2), 1.05, 5)

        # Blur folds and creases, then apply mask
        folds_creases = cv2.GaussianBlur(creases, (3, 3), 0)
        folds_creases = cv2.cvtColor(folds_creases, cv2.COLOR_GRAY2BGR)
        img = (img * folds_creases)

    # Apply wrinkles effect using overlay blend mode
    if apply_wrinkles:
        transform = wrinkles

        # Threshold wrinkles to create binary mask
        thresh = cv2.threshold(transform, 0.6, 1, cv2.THRESH_BINARY)[1]
        thresh = cv2.cvtColor(thresh, cv2.COLOR_GRAY2BGR)
        thresh_inv = 1 - thresh
        transform = cv2.cvtColor(transform, cv2.COLOR_GRAY2BGR)

        # Apply Photoshop-like overlay blend mode
        # For dark areas: multiply blend (2 * base * blend)
        # For light areas: screen blend (1 - 2 * (1-base) * (1-blend))
        low = 2.0 * img * transform
        high = 1 - 2.0 * (1 - img) * (1 - transform)
        img = low * thresh_inv + high * thresh

    # Convert back to uint8 and save
    img = (255 * img).clip(0, 255).astype(np.uint8)
    cv2.imwrite(output_image_path, img)

    return output_image_path


if __name__ == "__main__":
    """
    Example usage demonstrating the wrinkles and creases effects.
    """
    import argparse

    parser = argparse.ArgumentParser(
        description='Apply wrinkles and creases effects to ECG images'
    )
    parser.add_argument('-i', '--input', type=str, required=True,
                        help='Input image path')
    parser.add_argument('-o', '--output', type=str, required=True,
                        help='Output image path')
    parser.add_argument('--wrinkles', action='store_true',
                        help='Apply wrinkles effect')
    parser.add_argument('--creases', action='store_true',
                        help='Apply creases effect')
    parser.add_argument('-w', '--wrinkles-dir', type=str,
                        help='Directory containing wrinkle texture images')
    parser.add_argument('-ca', '--crease-angle', type=int, default=0,
                        help='Angle of crease lines (0-180 degrees)')
    parser.add_argument('-nv', '--num-vertical', type=int, default=3,
                        help='Number of vertical creases')
    parser.add_argument('-nh', '--num-horizontal', type=int, default=2,
                        help='Number of horizontal creases')

    args = parser.parse_args()

    result = apply_wrinkles_and_creases(
        input_image_path=args.input,
        output_image_path=args.output,
        wrinkles_texture_dir=args.wrinkles_dir,
        apply_wrinkles=args.wrinkles,
        apply_creases=args.creases,
        crease_angle=args.crease_angle,
        num_creases_vertically=args.num_vertical,
        num_creases_horizontally=args.num_horizontal
    )

    print(f"Processed image saved to: {result}")
