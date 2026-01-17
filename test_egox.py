#!/usr/bin/env python3
"""
EgoX Test Script v3
===================
Test the EgoX Modal deployment with raw videos or preprocessed examples.

Usage:
    # Process raw video (auto-preprocess + inference):
    python test_egox.py --video ./videos/my_video.mp4

    # Preprocess only (save for later):
    python test_egox.py --video ./videos/my_video.mp4 --preprocess-only

    # Run on preprocessed example:
    python test_egox.py --example joker

    # List available examples:
    python test_egox.py --list-examples

Note: Raw video processing includes automatic COLMAP + Depth-Anything-V2 preprocessing.
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path


def process_video(
    video_path: str,
    output_path: str = None,
    seed: int = 42,
    use_gga: bool = True,
    num_frames: int = 49,
    preprocess_only: bool = False,
    modal_file: str = "egox_modal.py",
) -> str:
    """
    Process a raw video using `modal run` CLI.
    Includes automatic preprocessing (COLMAP + depth estimation).
    """
    video_path = Path(video_path).resolve()

    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    # Determine output path
    if not output_path:
        output_path = video_path.parent / f"{video_path.stem}_ego.mp4"
    else:
        output_path = Path(output_path)

    print(f"\n{'='*60}")
    print(f"📹 Input:  {video_path}")
    if not preprocess_only:
        print(f"📁 Output: {output_path}")
    print(f"🎲 Seed:   {seed}")
    print(f"🔧 GGA:    {'enabled' if use_gga else 'disabled'}")
    print(f"🎬 Frames: {num_frames}")
    if preprocess_only:
        print(f"📦 Mode:   Preprocess only")
    print(f"{'='*60}")

    file_size_mb = video_path.stat().st_size / (1024 * 1024)
    print(f"📂 Video size: {file_size_mb:.2f} MB")

    # Build modal run command
    cmd = [
        "modal", "run", modal_file,
        "--video", str(video_path),
        "--seed", str(seed),
        "--num-frames", str(num_frames),
    ]

    if output_path and not preprocess_only:
        cmd.extend(["--output-path", str(output_path)])

    if not use_gga:
        cmd.append("--no-gga")

    if preprocess_only:
        cmd.append("--preprocess-only")

    print(f"🚀 Running: modal run {modal_file} --video ...")
    start_time = time.time()

    # Run modal command
    result = subprocess.run(
        cmd,
        capture_output=False,  # Show output in real-time
        text=True,
    )

    elapsed = time.time() - start_time

    if result.returncode != 0:
        raise RuntimeError(f"Modal run failed with exit code {result.returncode}")

    if preprocess_only:
        print(f"✅ Preprocessing complete in {elapsed:.1f}s")
        return "preprocessed"

    if output_path.exists():
        output_size_mb = output_path.stat().st_size / (1024 * 1024)
        print(f"✅ Complete in {elapsed:.1f}s")
        print(f"💾 Saved: {output_path} ({output_size_mb:.2f} MB)")
        return str(output_path)
    else:
        print(f"⚠️  Output file location: {output_path}")
        return str(output_path)


def run_example(
    example_name: str,
    output_path: str = None,
    seed: int = 42,
    use_gga: bool = True,
    modal_file: str = "egox_modal.py",
) -> str:
    """
    Run EgoX inference on a preprocessed example using `modal run` CLI.
    """
    print(f"\n{'='*60}")
    print(f"🎬 Example: {example_name}")
    print(f"🎲 Seed:    {seed}")
    print(f"🔧 GGA:     {'enabled' if use_gga else 'disabled'}")
    if output_path:
        print(f"📁 Output:  {output_path}")
    print(f"{'='*60}")

    # Build modal run command
    cmd = [
        "modal", "run", modal_file,
        "--example", example_name,
        "--seed", str(seed),
    ]

    if output_path:
        cmd.extend(["--output-path", output_path])

    if not use_gga:
        cmd.append("--no-gga")

    print(f"🚀 Running: modal run {modal_file} --example {example_name}...")
    start_time = time.time()

    # Run modal command
    result = subprocess.run(
        cmd,
        capture_output=False,  # Show output in real-time
        text=True,
    )

    elapsed = time.time() - start_time

    if result.returncode != 0:
        raise RuntimeError(f"Modal run failed with exit code {result.returncode}")

    # Determine actual output path
    actual_output = output_path if output_path else f"./{example_name}_ego_output.mp4"
    output_file = Path(actual_output)

    if output_file.exists():
        output_size_mb = output_file.stat().st_size / (1024 * 1024)
        print(f"✅ Complete in {elapsed:.1f}s")
        print(f"💾 Saved: {output_file} ({output_size_mb:.2f} MB)")
        return str(output_file)
    else:
        print(f"⚠️  Output file location: {actual_output}")
        return actual_output


def list_examples(modal_file: str = "egox_modal.py"):
    """List available preprocessed examples"""
    cmd = ["modal", "run", modal_file, "--list-examples"]
    subprocess.run(cmd, capture_output=False, text=True)


def deploy_app(modal_file: str = "egox_modal.py"):
    """Deploy the Modal app"""
    print("🚀 Deploying Modal app...")
    result = subprocess.run(
        ["modal", "deploy", modal_file],
        capture_output=False,
        text=True,
    )
    return result.returncode == 0


def run_preprocessed(
    preprocessed_dir: str,
    output_path: str = None,
    seed: int = 42,
    use_gga: bool = True,
    modal_file: str = "egox_modal.py",
) -> str:
    """
    Run inference on locally preprocessed data (from EgoPriorRenderer).

    Expected directory structure:
        preprocessed_dir/
        ├── exo.mp4           # Exocentric video (784x448, 49 frames)
        ├── ego_Prior.mp4     # Rendered ego prior (448x448, 49 frames)
        └── depth_maps/       # Depth maps from ViPE/MoGE
            ├── 0000.npy
            └── ...
    """
    prep_path = Path(preprocessed_dir).resolve()
    video_name = prep_path.name

    print(f"\n{'='*60}")
    print(f"📂 Running inference on preprocessed data")
    print(f"📁 Directory: {prep_path}")
    print(f"🎲 Seed:      {seed}")
    print(f"🔧 GGA:       {'enabled' if use_gga else 'disabled'}")
    if output_path:
        print(f"📁 Output:    {output_path}")
    print(f"{'='*60}")

    # Verify required files
    exo_path = prep_path / "exo.mp4"
    ego_prior_path = prep_path / "ego_Prior.mp4"
    depth_maps_dir = prep_path / "depth_maps"

    if not exo_path.exists():
        raise FileNotFoundError(f"Missing: {exo_path}")
    if not ego_prior_path.exists():
        raise FileNotFoundError(f"Missing: {ego_prior_path}")

    print(f"   ✅ exo.mp4: {exo_path.stat().st_size / 1024 / 1024:.2f} MB")
    print(f"   ✅ ego_Prior.mp4: {ego_prior_path.stat().st_size / 1024 / 1024:.2f} MB")

    if depth_maps_dir.exists():
        npy_files = list(depth_maps_dir.glob("*.npy"))
        print(f"   ✅ depth_maps/: {len(npy_files)} .npy files")
    else:
        print(f"   ⚠️  No depth_maps/ directory (GGA will be disabled)")

    # Build modal run command
    cmd = [
        "modal", "run", modal_file,
        "--preprocessed-dir", str(prep_path),
        "--seed", str(seed),
    ]

    if output_path:
        cmd.extend(["--output-path", output_path])

    if not use_gga:
        cmd.append("--no-gga")

    print(f"\n🚀 Running: modal run {modal_file} --preprocessed-dir ...")
    start_time = time.time()

    result = subprocess.run(cmd, capture_output=False, text=True)

    elapsed = time.time() - start_time

    if result.returncode != 0:
        raise RuntimeError(f"Modal run failed with exit code {result.returncode}")

    actual_output = output_path if output_path else f"./{video_name}_ego_output.mp4"
    output_file = Path(actual_output)

    if output_file.exists():
        output_size_mb = output_file.stat().st_size / (1024 * 1024)
        print(f"✅ Complete in {elapsed:.1f}s")
        print(f"💾 Saved: {output_file} ({output_size_mb:.2f} MB)")
        return str(output_file)
    else:
        print(f"⚠️  Output file location: {actual_output}")
        return actual_output


def test_repo_examples(
    output_path: str = None,
    seed: int = 42,
    modal_file: str = "egox_modal.py",
) -> str:
    """
    Test with the EgoX repo's sample videos (joker, ironman, etc.)
    This runs inference without GGA using the repo's preprocessed examples.
    """
    print(f"\n{'='*60}")
    print(f"🧪 Testing with EgoX repo sample videos")
    print(f"🎲 Seed:    {seed}")
    print(f"🔧 GGA:     disabled (repo samples don't include depth maps)")
    if output_path:
        print(f"📁 Output:  {output_path}")
    print(f"{'='*60}")

    cmd = [
        "modal", "run", modal_file,
        "--test-repo",
        "--seed", str(seed),
    ]

    if output_path:
        cmd.extend(["--output-path", output_path])

    print(f"🚀 Running: modal run {modal_file} --test-repo...")
    start_time = time.time()

    result = subprocess.run(cmd, capture_output=False, text=True)

    elapsed = time.time() - start_time

    if result.returncode != 0:
        raise RuntimeError(f"Modal run failed with exit code {result.returncode}")

    actual_output = output_path if output_path else "./repo_test_output.mp4"
    output_file = Path(actual_output)

    if output_file.exists():
        output_size_mb = output_file.stat().st_size / (1024 * 1024)
        print(f"✅ Complete in {elapsed:.1f}s")
        print(f"💾 Saved: {output_file} ({output_size_mb:.2f} MB)")
        return str(output_file)
    else:
        print(f"⚠️  Output file location: {actual_output}")
        return actual_output


def main():
    parser = argparse.ArgumentParser(
        description="Test EgoX Modal deployment with raw videos or preprocessed examples",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Test with repo's sample videos (joker, ironman, etc.):
    python test_egox.py --test-repo

    # Run on locally preprocessed data (from EgoPriorRenderer):
    python test_egox.py --preprocessed-dir ./my_preprocessed_video/

    # Process raw video (auto-preprocess + inference):
    python test_egox.py --video ./videos/my_video.mp4

    # Run on preprocessed example:
    python test_egox.py --example joker

    # List available examples:
    python test_egox.py --list-examples

    # Deploy app first:
    python test_egox.py --deploy

Preprocessed directory structure (from EgoPriorRenderer):
    my_preprocessed_video/
    ├── exo.mp4           # Exocentric video (784x448, 49 frames)
    ├── ego_Prior.mp4     # Rendered ego prior (448x448, 49 frames)
    └── depth_maps/       # Depth maps from ViPE/MoGE
        ├── 0000.npy
        ├── 0001.npy
        └── ...
        """
    )

    # Input options (mutually exclusive-ish)
    parser.add_argument(
        "--test-repo", "-t",
        action="store_true",
        help="Test with repo's sample videos (joker, ironman, etc.) - no preprocessing needed"
    )

    parser.add_argument(
        "--preprocessed-dir", "-p",
        type=str,
        help="Path to directory with preprocessed data (exo.mp4, ego_Prior.mp4, depth_maps/)"
    )

    parser.add_argument(
        "--video", "-v",
        type=str,
        help="Path to raw video file (will auto-preprocess)"
    )

    parser.add_argument(
        "--example", "-e",
        type=str,
        help="Name of preprocessed example to run (e.g., 'joker')"
    )

    parser.add_argument(
        "--list-examples", "-l",
        action="store_true",
        help="List available preprocessed examples"
    )

    # Processing options
    parser.add_argument(
        "--preprocess-only",
        action="store_true",
        help="Only preprocess the video, don't run inference"
    )

    parser.add_argument(
        "--output-path", "-o",
        type=str,
        default=None,
        help="Output path for generated video"
    )

    parser.add_argument(
        "--seed", "-s",
        type=int,
        default=42,
        help="Random seed (default: 42)"
    )

    parser.add_argument(
        "--no-gga",
        action="store_true",
        help="Disable Geometry-Guided Attention"
    )

    parser.add_argument(
        "--num-frames", "-n",
        type=int,
        default=49,
        help="Number of frames to process (default: 49)"
    )

    # Infrastructure options
    parser.add_argument(
        "--modal-file",
        type=str,
        default="egox_modal.py",
        help="Path to Modal app file (default: egox_modal.py)"
    )

    parser.add_argument(
        "--deploy",
        action="store_true",
        help="Deploy the Modal app"
    )

    args = parser.parse_args()

    # Check modal file exists
    modal_file = Path(args.modal_file)
    if not modal_file.exists():
        print(f"❌ Modal file not found: {modal_file}")
        print("   Make sure egox_modal.py is in the current directory")
        sys.exit(1)

    # Deploy
    if args.deploy:
        if deploy_app(str(modal_file)):
            print("✅ Deployment successful!")
        else:
            print("❌ Deployment failed")
            sys.exit(1)
        return

    # Test with repo's sample videos
    if args.test_repo:
        print(f"\n🎬 EgoX Test Script v3")
        print(f"   Modal file: {modal_file}")
        print(f"   Mode: Repo sample test (joker, ironman, etc.)")

        try:
            output = test_repo_examples(
                output_path=args.output_path,
                seed=args.seed,
                modal_file=str(modal_file),
            )
            print(f"\n{'='*60}")
            print("📊 Result: SUCCESS")
            print(f"{'='*60}")
            print(f"📁 Output: {output}")
        except Exception as e:
            print(f"\n{'='*60}")
            print("📊 Result: FAILED")
            print(f"{'='*60}")
            print(f"❌ Error: {e}")
            sys.exit(1)
        return

    # Run on locally preprocessed data (from EgoPriorRenderer)
    if args.preprocessed_dir:
        print(f"\n🎬 EgoX Test Script v3")
        print(f"   Modal file: {modal_file}")
        print(f"   Mode: Locally preprocessed data")

        try:
            output = run_preprocessed(
                preprocessed_dir=args.preprocessed_dir,
                output_path=args.output_path,
                seed=args.seed,
                use_gga=not args.no_gga,
                modal_file=str(modal_file),
            )
            print(f"\n{'='*60}")
            print("📊 Result: SUCCESS")
            print(f"{'='*60}")
            print(f"📁 Output: {output}")
        except Exception as e:
            print(f"\n{'='*60}")
            print("📊 Result: FAILED")
            print(f"{'='*60}")
            print(f"❌ Error: {e}")
            sys.exit(1)
        return

    # List examples
    if args.list_examples:
        list_examples(str(modal_file))
        return

    # Process raw video
    if args.video:
        print(f"\n🎬 EgoX Test Script v3")
        print(f"   Modal file: {modal_file}")
        print(f"   Mode: Raw video processing")

        try:
            output = process_video(
                video_path=args.video,
                output_path=args.output_path,
                seed=args.seed,
                use_gga=not args.no_gga,
                num_frames=args.num_frames,
                preprocess_only=args.preprocess_only,
                modal_file=str(modal_file),
            )
            print(f"\n{'='*60}")
            print("📊 Result: SUCCESS")
            print(f"{'='*60}")
            if not args.preprocess_only:
                print(f"📁 Output: {output}")
        except Exception as e:
            print(f"\n{'='*60}")
            print("📊 Result: FAILED")
            print(f"{'='*60}")
            print(f"❌ Error: {e}")
            sys.exit(1)
        return

    # Process example
    if args.example:
        print(f"\n🎬 EgoX Test Script v3")
        print(f"   Modal file: {modal_file}")
        print(f"   Mode: Preprocessed example")

        try:
            output = run_example(
                example_name=args.example,
                output_path=args.output_path,
                seed=args.seed,
                use_gga=not args.no_gga,
                modal_file=str(modal_file),
            )
            print(f"\n{'='*60}")
            print("📊 Result: SUCCESS")
            print(f"{'='*60}")
            print(f"📁 Output: {output}")
        except Exception as e:
            print(f"\n{'='*60}")
            print("📊 Result: FAILED")
            print(f"{'='*60}")
            print(f"❌ Error: {e}")
            sys.exit(1)
        return

    # No input specified
    parser.print_help()
    print("\n❌ Please specify one of:")
    print("   --test-repo                    Test with repo samples")
    print("   --preprocessed-dir <path>      Run on locally preprocessed data")
    print("   --video <path>                 Process raw video")
    print("   --example <name>               Run on preprocessed example")
    sys.exit(1)


if __name__ == "__main__":
    main()
