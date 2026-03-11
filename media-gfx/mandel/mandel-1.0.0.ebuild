# Copyright 2025 Gentoo Authors
# Distributed under the terms of the GNU General Public License v2

EAPI=8

inherit cmake cuda desktop

DESCRIPTION="GPU-accelerated Mandelbrot set renderer using CUDA and Qt6"
HOMEPAGE="https://bitbucket.org/letonga/mandel"
SRC_URI="https://bitbucket.org/letonga/mandel/get/v${PV}.tar.gz -> ${P}.tar.gz"

LICENSE="MIT"
SLOT="0"
KEYWORDS="~amd64"
IUSE=""

REQUIRED_USE=""

RDEPEND="
	dev-qt/qtbase:6[gui,opengl,widgets]
	dev-qt/qtbase:6=[network]
	dev-util/nvidia-cuda-toolkit
"

DEPEND="
	${RDEPEND}
	dev-build/cmake
"

# ImageMagick needed for icon scaling
BDEPEND="
	dev-build/cmake
	media-gfx/imagemagick
"

src_unpack() {
	default
	# Bitbucket extracts to letonga-mandel-<hash>, rename to standard ${P}
	mv "${WORKDIR}"/letonga-${PN}-* "${WORKDIR}/${P}" || die "Failed to rename source directory"
}

pkg_pretend() {
	if [[ ! -d /dev/nvidiactl ]]; then
		ewarn "NVIDIA device nodes not found at /dev/nvidiactl"
		ewarn "Make sure the NVIDIA drivers are loaded"
	fi

	if [[ -z "${CUDA_PATH}" ]]; then
		export CUDA_PATH="/opt/cuda"
	fi

	if [[ ! -d "${CUDA_PATH}" ]]; then
		eerror "CUDA not found at ${CUDA_PATH}"
		eerror "Please set CUDA_PATH to your CUDA installation directory"
		die "CUDA is required to build this package"
	fi
}

src_prepare() {
	cmake_src_prepare

	# Ensure CUDA_ARCH is set for the user's GPU
	if [[ -z "${CUDA_ARCH}" ]]; then
		# Detect CUDA architecture or use a reasonable default
		einfo "CUDA_ARCH not set, using default architectures"
		export CUDA_ARCH="sm_61;sm_70;sm_75;sm_80;sm_86;sm_89;sm_90"
	fi
}

src_configure() {
	local mycmakeargs=(
		-DCMAKE_CUDA_COMPILER="${CUDA_PATH}/bin/nvcc"
		-DCMAKE_CUDA_ARCHITECTURES="61;70;75;80;86;89;90"
	)

	cmake_src_configure
}

src_compile() {
	# Set CUDA paths for compilation
	export PATH="${CUDA_PATH}/bin:${PATH}"
	export NVCCFLAGS="-ccbin $(tc-getCXX)"

	cmake_src_compile
}

src_install() {
	# CMakeLists.txt doesn't have an install target, install manually
	dobin "${BUILD_DIR}/mandel"

	# Install icon at standard sizes
	local size
	for size in 16 32 48 64 128 256; do
		newicon -s ${size} "${S}/Mandel.png" "mandel.png"
	done

	# Create and install .desktop file
	make_desktop_entry mandel "Mandel" mandel "Graphics;Education;Science;"
}

pkg_postinst() {
	elog "Mandel has been installed successfully!"
	elog "This package requires NVIDIA GPU with CUDA support to run."
	elog ""
	elog "To run:"
	elog "  mandel"
}
