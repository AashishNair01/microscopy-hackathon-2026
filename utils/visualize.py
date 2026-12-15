from tqdm import tqdm
from pathlib import Path
from matplotlib import pyplot as plt

from matplotlib.animation import FuncAnimation, PillowWriter

from ase.io import read, write
from ase.visualize.plot import plot_atoms

# def xyz_to_traj(xyz_path : str|Path, traj_path=None):
#     if traj_path == None:
#         traj_path = xyz_path.with_suffix(".traj") 
#     atoms = read(xyz_path, index=":")
#     write(traj_path, atoms)
    
def traj_to_gif(traj_path : str|Path, gif_path=None, rotation="0x", radii=0.8, fps=5, end_frames=0, show_progress=True):
    # works with both .xyz and .traj files

    if gif_path == None:
        gif_path = traj_path.with_suffix(".gif")
    
    # Load all frames
    traj_path = Path(traj_path)
    traj = read(traj_path, index=":")

    # Create figure
    fig, ax = plt.subplots(figsize=(5, 5))
    if show_progress:
        progress = tqdm(desc=f"Plotting {traj_path}", total=len(traj)+end_frames)

    def update(i):
        if i < len(traj):
            ax.clear()
            plot_atoms(traj[i], ax, rotation=rotation, radii=radii)
            energy = traj[i].calc.results.get("energy") if traj[i].calc is not None else None
            title = f"Step {i}" if energy is None else f"Step {i}   E = {energy:.3f} eV"
            ax.set_title(title)
            ax.axis("off")        
            
        if show_progress: progress.update()
    
    anim = FuncAnimation(fig, update, frames=len(traj)+end_frames, interval=200)
    anim.save(gif_path, writer=PillowWriter(fps=fps))
    plt.close(fig)

    if show_progress: progress.close()

def xyz_to_image(xyz_path : str|Path, img_path=None, index=0, rotation="0x", radii=0.8):
    # index: a frame number (negative counts from the end), or "all" to save
    # every frame as <img_path>_0, <img_path>_1, ...

    if img_path is None:
        img_path = Path(xyz_path).with_suffix(".jpg")
    img_path = Path(img_path)

    if index == "all":
        frames = read(xyz_path, index=":")
        img_paths = [img_path.with_stem(f"{img_path.stem}_{i}") for i in range(len(frames))]
    else:
        frames = [read(xyz_path, index=index)]
        img_paths = [img_path]

    for atoms, path in zip(frames, img_paths):
        fig, ax = plt.subplots(figsize=(5, 5))
        plot_atoms(atoms, ax, rotation=rotation, radii=radii)
        ax.axis("off")
        fig.savefig(path, dpi=200, bbox_inches="tight")
        plt.close(fig)
