import os
from collections import Counter

import glasbey
import matplotlib.pyplot as plt
import numpy as np
import yaml
from matplotlib.offsetbox import AnnotationBbox, OffsetImage, TextArea, VPacker
from pathlib import Path
from PIL import Image
from sklearn.decomposition import PCA

############################################################################################################
# HELPER FUNCTIONS
#############################################################################################################

def load_config(project_root):
    """Load the user's untracked path configuration."""
    config_path = Path(project_root) / "config.yaml"
    if not config_path.is_file():
        raise FileNotFoundError(
            "config.yaml was not found. Copy config.example.yaml to config.yaml "
            "and add the paths to datasets you are authorized to access."
        )
    with config_path.open(encoding="utf-8") as file:
        return yaml.safe_load(file) or {}


def configured_path(config, key, project_root, must_exist=True):
    """Return a configured path, resolving relative values from the repository root."""
    value = config.get("paths", {}).get(key)
    if not value:
        raise ValueError(f"Set paths.{key} in config.yaml before running this notebook.")

    path = Path(value).expanduser()
    if not path.is_absolute():
        path = Path(project_root) / path
    path = path.resolve()

    if must_exist and not path.exists():
        raise FileNotFoundError(f"Configured path does not exist: {path}")
    return path

def relabel_by_size(labels):
    labels = np.array(labels)
    counts = Counter(labels[labels != -1])  # only non -1
    # Sort clusters by size (descending)
    sorted_clusters = sorted(counts.keys(), key=lambda x: counts[x], reverse=True)

    # Build mapping: cluster -> new label
    new_labels_map = {old: i+1 for i, old in enumerate(sorted_clusters)}

    # Apply mapping, keeping -1 untouched
    relabeled = np.array([new_labels_map.get(lbl, -1) for lbl in labels])

    return relabeled

############################################################################################################
# PLOTTING PROJECTIONS
############################################################################################################

def print_pca_variations(vectors, variance_threshold=0.8, show=True, num_components=20, xlim=None, ratio=True):
        # Assuming 'vectors' is your list of feature vectors
        X = np.array(vectors)  # Convert list of vectors to a numpy array

        # Initialize PCA
        pca = PCA(n_components=min(X.shape[0], X.shape[1]), random_state=42)  # Set n_components to the minimum of the number of samples or features
        pca.fit(X)

        # Explained variance
        explained_variance = pca.explained_variance_
        explained_variance_ratio = pca.explained_variance_ratio_
        cumulative_variance = np.cumsum(explained_variance_ratio)  # Compute the cumulative sum of explained variance ratios

        if variance_threshold:
                # Find the number of components needed to reach the 0.8 threshold
                num_components = np.where(cumulative_variance >= variance_threshold)[0][0] + 1

        if show:
                # Plotting
                plt.figure(figsize=(10, 6))
                
                if ratio:
                        plt.plot(range(1, len(explained_variance_ratio) + 1), explained_variance_ratio, alpha=0.5, label='Individual explained variance')
                else:
                        plt.plot(range(1, len(explained_variance) + 1), explained_variance, alpha=0.5, label='Individual explained variance')

                if variance_threshold:
                        # Highlight components under the threshold
                        plt.axvline(x=num_components, color='green', label=f'{variance_threshold} Variance Threshold')
                else:
                        # Highlight components under the threshold
                        plt.axvline(x=num_components, color='green', label=f'{num_components} components')

                if xlim:
                        plt.xlim(0, xlim)
                plt.ylim(0, 0.5*max(explained_variance))
                if ratio:
                        plt.ylabel('Explained variance ratio')
                else: 
                        plt.ylabel('Eigenvalues')
                plt.xlabel('Principal components')
                plt.title('Explained Variance by Principal Components (Scree Plot)')
                plt.legend()
                plt.show()

        vectors_reduced = PCA(n_components=num_components, whiten=False, random_state=42).fit_transform(X)
        vectors_whitened = PCA(n_components=num_components, whiten=True, random_state=42).fit_transform(X)

        # Information about the transformation
        print(f"Original feature vector shape: {X.shape}")
        print(f"Reduced feature vector shape: {vectors_reduced.shape}")

        if variance_threshold:  
                print(f"Number of components to retain (to reach {variance_threshold} variance explained): {num_components}")
        else:
                print(f"Variance explained by {num_components} components: {cumulative_variance[num_components - 1]}")

        return vectors_reduced, vectors_whitened, explained_variance_ratio, num_components


def print_projection(clusters, 
                     model_dict, 
                     projection, 
                     show_images=False, 
                     with_filenames=False,
                     cleaned=False,
                     clusters_per_marker=None,
                     centroid_label=False,
                     image_labels=None,
                     cluster_descriptions=None,
                     zoom=1):

    clusters = np.array(clusters)
    print("# Vectors: ", len(clusters))
    unique_labels = np.unique(clusters)

    if len(unique_labels) > 40:
        print_labels = False
    else:
        print_labels = True

    # Create a color map
    color_map = glasbey.create_palette(palette_size=len(unique_labels), chroma_bounds=(60, 100), lightness_bounds=(30, 80))

    if show_images or (cluster_descriptions is not None):

        IMAGE_SIZE = (50, 50)  # Resize images for plotting
        SPRITE_FILE = model_dict['sprite']
        filenames = model_dict['filenames']
        NUM_IMAGES = len(filenames)
        if cleaned:
            filenames_inliers = model_dict['filenames_inliers']

        indices = np.arange(NUM_IMAGES)
        
        # Load the sprite image
        sprite_image = Image.open(SPRITE_FILE)
        sprite_width, sprite_height = sprite_image.size
        grid_size = int(np.ceil(np.sqrt(NUM_IMAGES)))

        def get_sprite_image(sprite_image, index, image_size, grid_size):
            row = index // grid_size
            col = index % grid_size
            left = col * image_size[0]
            upper = row * image_size[1]
            right = left + image_size[0]
            lower = upper + image_size[1]
            # Ensure the sprite extraction doesn't go out of bounds
            if right > sprite_width or lower > sprite_height:
                return None
            return sprite_image.crop((left, upper, right, lower))
    
    if show_images:
        
        fig, ax = plt.subplots(figsize=(40, 40))
        
        text_labels = []
        # Plot the data points with unique colors for each cluster

        colors = {}

        for j, label in enumerate(unique_labels):

            if label == -1:
                colors[label] = '#dbdbdb'
            else:
                colors[label] = color_map[j]

        for i, (x, y) in enumerate(projection):
                
            img_index = indices[i]
            img_index = filenames.index(filenames_inliers[img_index]) if cleaned else img_index
            img = get_sprite_image(sprite_image, img_index, IMAGE_SIZE, grid_size)
            if img is not None:
                img = np.array(img)
                
                im = OffsetImage(img, zoom=zoom)  # Adjust zoom if needed

                ab = AnnotationBbox(im, (x, y), frameon=True, bboxprops=dict(edgecolor=colors[clusters[i]],linewidth=6*zoom), pad=0)
                ax.add_artist(ab)

                if with_filenames:
                    ax.text(x, y - 5 * zoom, filenames[img_index], fontsize=8, ha='center', va='top', color='black')

        if print_labels:
            
            for j, label in enumerate(unique_labels):

                if label == -1:
                    color = '#dbdbdb'
                else:
                    color = color_map[j]
                    
                mask = np.array(clusters) == label

                # Calculate the centroid of each cluster
                centroid = np.mean(projection[mask], axis=0)

                # Add cluster label near the centroid
                text_labels.append(ax.text(centroid[0], centroid[1], f'Cluster {label}', fontsize=12, fontweight='bold',
                        ha='center', va='center', bbox=dict(facecolor=color, edgecolor='black', boxstyle='round,pad=0.3')))
                
                # Adjust the positions of the text labels to avoid overlaps
                #adjust_text(text_labels, projection[:, 0], projection[:, 1], ax=ax, arrowprops=dict(arrowstyle='->', color='black'))

        # Set plot limits and labels
        ax.set_xlim(projection[:, 0].min()-1, projection[:, 0].max()+1)
        ax.set_ylim(projection[:, 1].min()-1, projection[:, 1].max()+1)
        ax.set_title("2D Embedding with Images")
        ax.set_xlabel("Dimension 1")
        ax.set_ylabel("Dimension 2")
        ax.axis('off')
        
        plt.tight_layout()
        plt.show()
                
    if show_images==False:
        
        text_labels = []
        
        # Create a figure and axis
        fig, ax = plt.subplots(figsize=(15, 15))

        # Plot the data points with unique colors for each cluster
        for i, label in enumerate(unique_labels):

            if label == -1:
                color = '#dbdbdb'
                shape = 'o'
            else:
                color = color_map[i]
                shape = 'o'
                if clusters_per_marker:
                    if (i // clusters_per_marker == 0):
                        shape = 'o'
                    if (i // clusters_per_marker == 1):
                        shape = '^'
                    if (i // clusters_per_marker == 2):
                        shape = 's'
                    if (i// clusters_per_marker == 3):
                        shape = 'd'    
                    if (i // clusters_per_marker == 4):
                        shape = 'P'
                    if (i // clusters_per_marker == 5):
                        shape = '*'
                    if (i// clusters_per_marker >= 6):
                        shape = 'X'
            
            mask = np.array(clusters) == label
                    
            ax.scatter(projection[mask, 0], projection[mask, 1], color=color, label=f'Cluster {label}', marker=shape, edgecolor=color, alpha=0.5, s=15)
            ax.set_title("2D Embedding with Images")
            ax.set_xlabel("Dimension 1")
            ax.set_ylabel("Dimension 2")
            ax.axis('off')
            
            if print_labels:
                
                if centroid_label:

                    # Calculate the centroid of each cluster
                    centroid = np.mean(projection[mask], axis=0)

                    # Add cluster label near the centroid
                    text_labels.append(ax.text(centroid[0], centroid[1], f'Cluster {label}', fontsize=14, fontweight='bold',
                            ha='center', va='center', bbox=dict(facecolor=color, edgecolor='black', boxstyle='round,pad=0.3')))
                    
                elif cluster_descriptions is not None:
                    
                    #indices = np.arange(NUM_IMAGES)

                    if image_labels is not None and (label != -1):
                        if image_labels == "random":
                            # Get the indices where mask equals 1 and choose a random one
                            indices = np.where(mask == 1)[0]
                            if indices.size > 0:
                                chosen_index = np.random.choice(indices)
                                image_idx = chosen_index

                        print("LABEL", label)
                        
                        # Find the (x, y) location of the image in the projection
                        x, y = projection[image_idx]

                        ax.plot(x, y, 'o', markersize=12, markeredgecolor='black', markerfacecolor=color)
                        
                        # Compute direction to move label outward (from centroid to point, then extend)
                        cluster_points = projection[clusters == label]
                        centroid = np.mean(cluster_points, axis=0)
                        direction = np.array([x, y]) - centroid
                        direction = direction / (np.linalg.norm(direction) + 1e-8)
                        # Place label outside the convex hull of the cluster
                        label_offset = 2.0  # adjust as needed
                        label_pos = np.array([x, y]) + direction * label_offset
            
                        # Draw a line from image to label
                        ax.plot([x, label_pos[0]], [y, label_pos[1]], color='black', linewidth=2)
            
                        # Add text label (description or fallback)
                        if cluster_descriptions is not None:
                            label_text = cluster_descriptions.loc[cluster_descriptions['cluster'] == label, 'description'].iloc[0]
                        else:
                            label_text = f"Cluster {label}"
                        ax.text(label_pos[0], label_pos[1], label_text, fontsize=10,
                                ha='center', va='bottom', bbox=dict(facecolor='white', edgecolor='black', boxstyle='round,pad=0.1'))

                        # Display the image below the text label
                        img = get_sprite_image(sprite_image, image_idx, IMAGE_SIZE, grid_size)
                        if img is not None:
                            img = np.array(img)
                            im = OffsetImage(img, zoom=zoom)
                            ab = AnnotationBbox(im, (label_pos[0], label_pos[1] - 1.5 * zoom), frameon=True, pad=0.2)
                            ax.add_artist(ab)

        plt.tight_layout()
        plt.show()

def _coerce_xy(val):
    """
    Accepts (x, y), [x, y], np.array([x, y]), or a string like 'x,y' or '(x, y)'.
    Returns (float(x), float(y)).
    """
    if isinstance(val, (tuple, list, np.ndarray)) and len(val) == 2:
        return float(val[0]), float(val[1])
    if isinstance(val, str):
        s = val.strip().strip('()[]')
        parts = s.split(',')
        if len(parts) == 2:
            return float(parts[0]), float(parts[1])
    raise ValueError(f"Cannot parse coordinates from: {val!r}")


def wrap_prefer_breaks(s: str, bad_map=None, max_width=10) -> str:
    if bad_map is None:
        bad_map = {' ': 0, ',': 1, '/': 1}
    lines = []
    line_start = 0
    last_break = None       # index of last seen break char
    last_break_keep = 0     # how many chars to include from the break

    for i, ch in enumerate(s):
        # track preferred breakpoints
        if ch in bad_map:
            last_break = i
            last_break_keep = bad_map[ch]

        # if we've exceeded width, break
        if i - line_start + 1 > max_width:
            if last_break is not None and last_break >= line_start:
                cut = last_break + last_break_keep
                lines.append(s[line_start:cut])
                line_start = last_break + 1
                last_break = None
                last_break_keep = 0
            else:
                # no good breakpoint in window: hard break before current char
                lines.append(s[line_start:i])
                line_start = i

    # add the remainder
    if line_start < len(s):
        lines.append(s[line_start:])

    return "\n".join(lines)

def print_projection_selected_images(clusters,
                                    model_dict, 
                                    projection, 
                                    show_images=False, 
                                    image_labels=None,
                                    cluster_descriptions=None,
                                    zoom=1,
                                    axis=False):

    clusters = np.array(clusters)
    print("# Vectors: ", len(clusters))
    unique_labels = np.unique(clusters)

    # color map
    color_map = glasbey.create_palette(
        palette_size=len(unique_labels),
        chroma_bounds=(60, 100),
        lightness_bounds=(30, 80)
    )

    # Optional image setup
    if show_images or (cluster_descriptions is not None):
        IMAGE_SIZE = (400, 400)
        filenames = model_dict['filenames']
        image_dir = model_dict['image_dir']
        def load_image_from_file(filename, image_dir, image_size):
            """Load and resize an image directly from file."""
            import cv2
            filepath = os.path.join(image_dir, str(filename))
            if not os.path.exists(filepath):
                return None
            img = cv2.imread(filepath)
            if img is None:
                return None
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, image_size)
            return Image.fromarray(img)

    # figure
    fig, ax = plt.subplots(figsize=(15, 15), dpi=300)

    proj = np.asarray(projection)

    # plot points
    for i, label in enumerate(unique_labels):
        if label == -1:
            color = '#dbdbdb'
            shape = 'o'
        else:
            color = color_map[i]
            shape = 'o'

        mask = (clusters == label)

        point_color = color

        ax.scatter(proj[mask, 0], proj[mask, 1],
                   color=point_color, label=f'Cluster {label}',
                   marker=shape, edgecolor="none", alpha=0.5, s=15)

    ax.set_xlabel("Dimension 1")
    ax.set_ylabel("Dimension 2")

    if not axis:
        ax.axis('off')

    # === MANUAL LABEL/IMAGE PLACEMENT =======================================
    # If you pass image_labels=="selected" (or "random") AND cluster_descriptions with:
    #   - a row for each cluster label
    #   - column 'selected_image' giving the filename to pull from the sprite
    #   - column 'coordinates' giving (x, y) for where to place the box
    # we will drop the box at exactly those coordinates.
    if (cluster_descriptions is not None) and (image_labels is not None):
        for i, label in enumerate(unique_labels):
            if label in (-1, 0):  # match your previous exclusions
                continue

            # pick image index
            if image_labels == "random":
                idxs = np.where(clusters == label)[0]
                if idxs.size == 0:
                    continue
                image_idx = int(np.random.choice(idxs))
            elif image_labels == "selected":
                # lookup filename from table, then map to filenames list
                filename = cluster_descriptions.loc[
                    cluster_descriptions['cluster'] == label, 'selected_image'
                ].iloc[0]
                image_idx = filenames.index(filename)
            else:
                continue  # unknown mode -> skip

            # tail point (data location of chosen image)
            tail_x, tail_y = proj[image_idx]

            # head/box location (your manual coordinates)
            coord_val = cluster_descriptions.loc[
                cluster_descriptions['cluster'] == label, 'coordinates'
            ].iloc[0]
            box_x, box_y = _coerce_xy(coord_val)

            # optional highlight of the chosen point
            ax.plot(tail_x, tail_y, 'o', markersize=4, markeredgecolor='black',
                    markerfacecolor=color_map[i] if label != -1 else '#dbdbdb')

            # load image directly from file
            img = load_image_from_file(filenames[image_idx], image_dir, IMAGE_SIZE)
            if img is None:
                continue

            im = OffsetImage(np.array(img), zoom=zoom)

            if 'description' in cluster_descriptions.columns:
                
                description = cluster_descriptions.loc[
                                  cluster_descriptions['cluster'] == label, 'description'
                              ].iloc[0]

                description_new = wrap_prefer_breaks(description, max_width=15)
                label_text = f"{label}\n" + description_new
                textarea = TextArea(label_text, textprops=dict(fontsize=20, horizontalalignment="center", fontfamily="arial"))
                packed = VPacker(children=[textarea, im], align="center", pad=0, sep=5)
            else:
                packed = im  # just the image

            ab = AnnotationBbox(
                packed,
                xy=(tail_x, tail_y),      # arrow tail at data point
                xybox=(box_x, box_y),     # your manual coordinates
                xycoords='data',
                boxcoords='data',
                frameon=False,
                bboxprops=dict(boxstyle='round,pad=0.1', facecolor='white', edgecolor='black'),
                arrowprops=dict(arrowstyle='-', lw=1, color='black')
            )
            ax.add_artist(ab)
    # ========================================================================

    plt.tight_layout()
    plt.show()
