"""TensorFlow Data Validation external dependencies that can be loaded in WORKSPACE files.
"""

load("@bazel_tools//tools/build_defs/repo:git.bzl", "git_repository")

def tf_data_validation_workspace():
    """All TensorFlow Data Validation external dependencies."""

    git_repository(
        name = "com_github_tensorflow_metadata",
        commit = "01c4b46f72cb0f5754ec1639b77b41efee6f35fb",
        remote = "https://github.com/tensorflow/metadata.git",
    )

    git_repository(
        name = "com_github_tfx_bsl",
        commit = "30b77f5e1e4dfb8f836363a416be3b44df4b6bc2",
        remote = "https://github.com/tensorflow/tfx-bsl.git",
    )
