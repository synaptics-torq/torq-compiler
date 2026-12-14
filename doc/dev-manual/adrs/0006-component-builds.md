# ADR 0006: Component builds

## Status

Proposed | Accepted | **Implemented**

## Context

The Torq software stack comprises many components with different build systems, toolchains,
and tools. Each component depends on only a subset of the source tree and on build artifacts
from a subset of the other components.

Currently, each component is built independently using dedicated scripts and workflows. Some
components have ad hoc mechanisms for skipping compilation when their sources have not changed,
and others provide mechanisms for downloading prebuilt versions corresponding to specific
sources and dependencies.

Components have three types of dependencies:

- The component's build scripts
- Sources available through the top-level repository (e.g., source files, Git submodules and
  gitlink entries, and `requirements.txt` files)
- Build artifacts from other components

The component's declared repository inputs and dependency graph are determined by a specific
commit ID of the top-level repository, but there is no standardized way to identify them.
Build parameters and parts of the build environment can also affect outputs, so the repository
commit alone does not necessarily determine the complete build.

Components produce two types of build artifacts:

- Archives (e.g., tarballs, zip files, pip wheels)
- Docker images

The main problem with the current approach is that there is no systematic way to detect changes
or retrieve previously built artifacts corresponding to a given set of sources and dependencies.

This leads to:

- Unnecessary rebuilds when a component's sources and dependencies have not changed
- Many scripts implementing ad hoc build logic for different components
- Workflow jobs that slow down the overall build process, even for no-op builds

## Decision

The component management system addresses these issues by providing the following features:

1. Determine whether a component's declared inputs have changed between root commits. This
   includes checking whether its sources or any of its dependency artifacts have changed.

2. Retrieve all sources and dependency artifacts for a component at a specified root commit.

3. Build and store a component's artifacts at a specified root commit, using that component's
   sources and dependencies.

### Component manifests

Each component has a manifest describing:

- The component's sources and build scripts
- Dependencies on other components
- The build environment, including a Docker image produced by another component or referenced
  from a registry, and optionally a native runner requirement
- The artifacts produced by the component

Components run either in a Docker environment or natively on a host with a required OS family.
Containerized builds reduce reliance on undeclared host dependencies, but neither a native host's
exact environment nor every external input is pinned by the runner setting.

### Caching

The system caches metadata about previously built components, their sources, and dependencies,
along with build artifacts, to avoid redundant builds. These caches are accessible from developer
machines and CI/CD pipelines, subject to configured permissions.

The cache locations available to read or write are configured for each build invocation. In a
deployment, access can be organized into three cache levels, listed below in increasing order of
stability:

- **Local:** Stored on the developer's machine (in a local directory and Docker daemon) for quick
  access to previously built components and artifacts. Developers can write to this cache.
- **WIP:** Stored in the cloud (S3 and ECR) and accessible to WIP branches. CI/CD pipelines for
  WIP branches can write to this cache; developers can only read from it.
- **Protected:** Stored in the cloud (S3 and ECR). Only CI/CD pipelines for protected branches
  can write to this cache; other branches and developers can only read from it.

Forge does not select cache levels based on the branch or build actor; the configured cache
locations and their read/write permissions determine what an invocation can access. A cache hit
from a remote endpoint populates the local cache but is not copied to another remote endpoint.
Newly built artifacts are published to configured writable endpoints. To preserve the intended
trust boundaries, CI configuration must ensure that protected builds use protected dependencies
and that less-trusted builds cannot write to protected locations.

#### Compiler caching with sccache

Script components can opt in to sccache in their manifest. The tool uses a local disk cache and
an S3 backend configured through sccache environment variables; access to the remote cache is
controlled by the configured credentials and permissions.

### Hashes and artifacts

The caches can contain:

- A source hash for a component at a given root commit and build-parameter variant
- A set of named artifact hashes associated with a source hash
- An archive associated with an artifact hash
- A Docker image associated with an artifact hash

A cache entry is usable only if all declared outputs are present. For non-reproducible
builds, the same source hash may produce different hashes for the same named output
across builds; those versions of that output are assumed to be equivalent.

Hashes are computed as follows:

- **Source hash:** A SHA-256 hash of the Git object IDs for the component directory and declared
  source paths, the hashes of the specific dependency artifacts it selects, and any supplied
  build parameters. The component directory includes its manifest and build scripts; declared
  submodules are identified by their pinned Git commits.
- **Docker artifact hash:** The SHA-256 digest of the image configuration object (the image
  config digest). Forge uses this instead of a Docker daemon's image or registry manifest/index
  digest because those identifiers can vary when an image is re-encoded or stored in a different
  image store, while the config digest remains stable across those representations.
- **Archive artifact hash:** The hash of the archive file.

The source hash covers declared inputs, not every aspect of the build environment. The values of
passthrough environment variables and secrets are not included, and a mutable external image
reference identifies only its tag, not the image contents currently behind that tag. Builds
should not depend on such changing values for artifact identity; use immutable image digests and
stable, explicit build parameters where those inputs affect outputs.

### Build workflow

The command-line tool builds a set of components as follows:

1. Determine the root commit ID for the build.
2. Read component manifests and declared source object IDs from the top-level repository at that
   commit.
3. Traverse the requested components' dependency graph in depth-first order. For each component:
   1. Resolve dependency artifact hashes and compute or retrieve the source hash for this
      component at the selected commit. The source hash is based on the component directory and
      declared source Git object IDs, dependency artifact hashes, and build parameters.
   2. Look up artifacts using that source hash. Reuse them if all declared outputs are available.
      Otherwise:
      1. Obtain the component's sources from Git and its dependency artifacts from a cache. The
         depth-first traversal ensures that dependency artifacts are available first.
         Declared submodules (including explicitly listed nested submodules) are checked out
         at their pinned commits using depth-1, single-branch updates instead of cloning full
         history. Existing cached Git objects are retained.
      2. Build the component in the reusable cached worktree and store its artifacts locally and
         in configured writable remote caches.
      3. Update the cache metadata with the source and artifact hashes.

## Future work

- Improve and enforce build isolation and reproducibility of builds (notably on non-docker based
  builds)
- Pin native builds to specific runner images, OS versions, and toolchains. Currently, the runner
  setting checks only the host OS family and runs the build on that host.
- Optimize builds across adjacent commits by reusing a parent commit's cached source hash when
  declared source inputs and resolved dependency artifact hashes are unchanged. Currently, source
  hash records are keyed to the selected commit and build-parameter variant; builds do not look
  up a parent commit's source hash.
- Make output-affecting external inputs, such as resolved builder-image digests and relevant
  environment values, explicit and verifiable as part of cache identity.

## Alternatives

- No caching: Build all components from scratch. This approach is simple but is too expensive and 
  slow.

- Continue with per-component scripts: This requires little initial migration, but retains
  duplicated build and cache logic and does not provide a consistent view of component dependencies.
  Making sure these scripts are all correct is a significant maintenance burden.

- Use GitHub caches directly. Rejected: Since CI jobs run on AWS infrastructure, using GitHub
  caches would be inefficient, costly and potentially unreliable.

- Use existing build systems (e.g. Bazel, nix, cmake): The component system looks a lot like a build
  system, why re-invent the wheel? Rejected: Adopting bazel or nix requires a large investment in 
  rewriting the build logic for all components. In order to have a good bazel integration we should
  rewrite the inner logic of each component to fit the Bazel build model (or do some hacks). Bazel 
  and Nix provide input-based caching which requires acquiring the sources at each build or cache
  lookup which is per-se an issue in our setup. Caches in these two systems are not aligned with
  our usage. Cmake would require large amount of helper scripts to implement the same features. In
  order to avoid re-inventing a wheel we explicitly limit the component build system to artifact
  and environment management. We don't put any sophisticated scheduling logic. If that's will be 
  needed we will call the component build system from a full-fledged build system. In any case
  the component build system as describe will allow to declare component dependencies in manifests,
  this work will help a future migration to a more sophisticated build system.

## Consequences

### Positive

- Components can reuse artifacts when their sources and dependencies have not changed, reducing
  redundant work in local and CI builds.
- Component manifests make source inputs, dependencies, build environments, and outputs explicit
  and easier to inspect.
- Containerized builds reduce reliance on undeclared dependencies in the tree
- Separate cache permissions help protect stable and protected artifacts from writes by less
  trusted builds.
- When matching source-hash metadata is available, the tool can fetch a cached artifact without
  checking out the full component source tree or its submodules.

### Negative

- Component manifests must be kept in sync with each component's sources, build scripts,
  dependencies, environment, and outputs. Mitigation: Partial build isolation will help detect 
  inconsistencies and undeclared dependencies.  
- The project must maintain the standalone tool, cache metadata, storage integrations, and
  access policies across developer and CI environments. Mitigation: We limit the scope of the tool
  to artifact and environment management.
- Cache lookup, hashing, and artifact transfer add complexity and storage/network costs. Cache
  misses still require building the component. Mitigation: by using a unified tool and declarative
  manifests we limit the complexity exposed to the developers.
- Keeping artifacts separate across cache levels can duplicate storage and require rebuilding
  dependencies for more stable caches. Mitigation: this is an intentional choice to limit impact 
  of bugs in the caching tools and attacks on the cache.
