# The targets in this Dockerfile
#
# base              0.82GB
#   build           5.45GB
#     build_webap   5.46GB
#       build_dev   5.63GB
#   seechange       2.72GB
#   webap           2.72GB
#   dev             2.86GB

# ======================================================================
# The base target defines the base system that all other images
#   will be built on top of.

FROM debian:trixie-20261104 AS base

LABEL maintainer="Rob Knop <raknop@lbl.gov>"

SHELL ["/bin/bash", "-c"]

# Note: the purge of some pythons below is because there's a
#  version conflict with stuff installed later as a dependency by pip3.
#  (Gotta love duelling package managers.)

RUN apt-get update && \
    DEBIAN_FRONTEND="noninteractive" apt-get -y upgrade && \
    DEBIAN_FRONTEND="noninteractive" TZ="UTC" apt-get -y install -y --no-install-recommends \
      lsb-release \
      curl \
      emacs-nox \
      file \
      fitsverify \
      flex \
      git \
      imagemagick \
      libbz2-1.0 \
      libcfitsio-bin \
      libfftw3-bin \
      libgsl28 \
      liblapack3 \
      less \
      missfits \
      netcat-openbsd \
      netpbm \
      postgresql-client \
      procps \
      psfex \
      python3 \
      scamp \
      source-extractor \
      swarp \
      tzdata \
      unzip \
      vim-nox \
      wcslib-dev \
      wcslib-tools \
      wcstools \
      wget  \
    && apt-get -y purge python3-cffi-backend python3-requests python3-dateutil && \
    apt-get -y autoremove && \
    apt-get clean && \
    rm -rf /var/lib/apt/lists/*

# We want to be able to just run python
RUN ln -sf /usr/bin/python3 /usr/bin/python

# Make the sanitized Debian install of sextractor compatible with standard sextractor
RUN ln -sf /usr/bin/source-extractor /usr/bin/sex

# Also fix Debian's ideosyncratic capitalization of swarp
RUN ln -sf /usr/bin/SWarp /usr/bin/swarp

# Create a home directory so that packages can create
#   astromatic files if needed.
# In many actual use cases, /home will be a bind mount
RUN mkdir -p /home/.astropy
ENV HOME=/home
RUN chmod -R 777 /home

ENV LANG=C.UTF-8
ENV LANGUAGE=en_US:en
ENV LC_ALL=C.UTF-8

# Just in case we're writing to a archive directory directly,
# make sure directories we create will be group-writeable.
# This is the use case needed for LS4 on Perlmutter.
RUN umask 0002

# UV setup
ENV VIRTUAL_ENV=/venv
ENV UV_PROJECT_ENVIRONMENT=/venv

# Python stuff, trying to subvert injected stuff into containers
#   (e.g. by podman-hpc).
ENV PYTHONSTARTUP=""
ENV PYTHONNOUSERSITE="1"
ENV PYTHONUSERBASE="/tmp"
ENV PYTHONPATH=""

# Some final setups for sanity
ENV LESS=-XLRi
ENV PAGER="less -XLRi"

# ======================================================================
# Use a multistage Docker file so that we can install the packages
#   needed for compilation and the like while building things,
#   but don't include those packages in the final Docker image.

FROM base AS build

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

RUN apt-get update && \
    DEBIAN_FRONTEND="noninteractive" TZ="UTC" apt-get -y install -y --no-install-recommends \
      autoconf \
      automake \
      build-essential \
      cmake \
      gdb \
      gfortran \
      git \
      libbz2-dev \
      libcairo2-dev \
      libcfitsio-dev \
      libcurl4-openssl-dev \
      libfftw3-dev \
      libgsl-dev \
      libjpeg62-turbo-dev \
      liblapacke-dev \
      libnetpbm-dev \
      libopenblas-openmp-dev \
      libpq-dev \
      libssl-dev \
      libtool \
      m4 \
      pkg-config \
      python3-ipykernel \
      python3-venv \
      python3-dev \
      swig \
    && apt-get -y purge python3-cffi-backend python3-requests python3-dateutil

RUN mkdir /usr/src/seechange
WORKDIR /usr/src/seechange

# Copy all patch files to current working directory
RUN mkdir ./rules
ADD docker/application/patches/patch_* ./rules/

## NOT INCLUDING MPI FOR NOW SINCE ITS HUGE AND WE DON'T CURRENTLY USE IT
## TODO : if we ever uncomment this, need to edit the other stages
##   below to properly copy all the mpich stuff
#
# Need to install mpich here rather than via package manager to ensure
# ABI compatibility.
# ARG mpich_version=4.0.2
# ARG mpich_prefix=mpich-$mpich_version
# RUN curl -L https://www.mpich.org/static/downloads/$mpich_version/$mpich_prefix.tar.gz -O \
#     && tar xf $mpich_prefix.tar.gz \
#     && cd $mpich_prefix \
#     && ./configure FFLAGS=-fallow-argument-mismatch FCFLAGS=-fallow-argument-mismatch \
#     && make -j 16 \
#     && make install \

# Hotpants Alard/Lupton image subtraction
RUN git clone https://github.com/acbecker/hotpants.git \
&& cd hotpants \
    && patch < /usr/src/seechange/rules/patch_hotpants \
    && make -j8 CFITSIOINCDIR=/usr/include CFITSIOLIBDIR=/usr/lib \
    && cp hotpants /usr/bin

RUN mkdir /venv
RUN python3 -mvenv /venv

ENV UV_LINK_MODE=copy
ENV UV_COMPILE_BYTECODE=1

COPY pyproject.toml /usr/src/seechange

# Install *just* the SeeChange prereqs
# Reason: we don't want to have to rerun
#   this step when rebuilding the docker
#   image every time something somewhere
#   in the seechange tree changes.
# (Also add in the build deps.)
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip compile pyproject.toml | uv pip install -r - \
    && uv pip install setuptools setuptools-scm wheel

# astrometry.net
ARG astrometry_net_ver=0.98
RUN curl -L https://astrometry.net/downloads/astrometry.net-$astrometry_net_ver.tar.gz -O \
   && tar xf astrometry.net-$astrometry_net_ver.tar.gz \
   && cd astrometry.net-$astrometry_net_ver \
   && source /venv/bin/activate \
   && make \
   && make py \
   && make extra \
   && mkdir /astrometry.net \
   && make install INSTALL_DIR=/astrometry.net

# Pytorch
RUN --mount=type=cache,target=/root/.cache/uv \
  uv pip install torch==2.9.1+cpu --index-url https://download.pytorch.org/whl/cpu

# RBbot
# Remove the requirements.txt file because it will install
# a GPU version of pytorch, and we've already installed
# a CPU version above.
COPY extern/RBbot_inference /usr/src/seechange/RBbot_inference
RUN cd RBbot_inference \
    && rm -f requirements.txt \
    && touch requirements.txt \
    && uv pip install .

# Install seechange
COPY pyproject.toml /usr/src/seechange/pyproject.toml
COPY . .
RUN uv pip install --no-build-isolation --no-deps .


# ======================================================================
# Add packages needed for webap

FROM build AS build_webap

RUN --mount=type=cache,target=/root/.cache/uv \
  uv pip compile --extra=webap pyproject.toml | uv pip install -r -
     

# ======================================================================
# Add the packages needed for tests

FROM build_webap AS build_dev

RUN --mount=type=cache,target=/root/.cache/uv \
  uv pip compile --extra=test pyproject.toml | uv pip install -r -


# ======================================================================
FROM base AS seechange

COPY --from=build /usr/bin/hotpants /usr/bin/hotpants
COPY --from=build /astrometry.net/ /astrometry.net/
COPY --from=build /venv/ /venv/

ENV PATH=/venv/bin:$PATH
WORKDIR /home

# A gratuitous command so that the container will persist
CMD ["tail", "-f", "/etc/issue"]


# ======================================================================
FROM base AS webap

COPY --from=build_webap /usr/bin/hotpants /usr/bin/hotpants
COPY --from=build_webap /astrometry.net/ /astrometry.net/
COPY --from=build_webap /venv/ /venv/

ENV PATH=/venv/bin:$PATH
WORKDIR /home

# A gratuitous command so that the container will persist
# In actual usage, this will get replaced by a command that runs gunicorn
CMD ["tail", "-f", "/etc/issue"]


# ======================================================================
FROM base AS dev

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/
COPY --from=build_dev /usr/bin/hotpants /usr/bin/hotpants
COPY --from=build_dev /astrometry.net/ /astrometry.net/
COPY --from=build_dev /venv/ /venv/

ENV PATH=/venv/bin:$PATH
WORKDIR /home

# A gratuitous command so that the container will persist
CMD ["tail", "-f", "/etc/issue"]
