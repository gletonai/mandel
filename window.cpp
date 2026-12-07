// copyright by letonga 2015

#include "window.h"
#include "glwidget.h"
#include "backend_probe.h"
#include "compute_backend.h"
#include <QSurfaceFormat>

window::window() {
	QSurfaceFormat fmt;
	fmt.setSamples(4);
	QSurfaceFormat::setDefaultFormat(fmt);
    GLWidget *glw = new GLWidget(this);
    setCentralWidget(glw);
	
	QMenuBar *mb = menuBar();
	
	{
		m_quitAction = new QAction("Quit", this);
		m_quitAction->setShortcut(QKeySequence(Qt::Key_Q));
		connect(m_quitAction, SIGNAL(triggered()), SLOT(close()) );
		mb->addMenu("File")->addAction(m_quitAction);
	}
	{
		QActionGroup* kernelGroup = new QActionGroup(this);
		kernelGroup->setExclusive(true);

		m_floatAction = new QAction("Float", this);
		m_floatAction->setShortcut(QKeySequence(Qt::Key_F));
		m_floatAction->setCheckable(true);
		kernelGroup->addAction(m_floatAction);
		connect(m_floatAction, SIGNAL(triggered()), glw, SLOT(useFloat()));

		m_doubleAction = new QAction("Double", this);
		m_doubleAction->setShortcut(QKeySequence(Qt::Key_D));
		m_doubleAction->setCheckable(true);
		kernelGroup->addAction(m_doubleAction);
		m_floatAction->setChecked(true); // GLWidget default precision
		connect(m_doubleAction, SIGNAL(triggered()), glw, SLOT(useDouble()));

		QMenu* m = mb->addMenu("Kernel");
		m->addAction(m_floatAction);
		m->addAction(m_doubleAction);

		const BackendProbe& probe = probeComputeBackends();
		const ComputeApi active = preferredComputeApi();

		// Only offer the backend switch when more than one was compiled. A
		// single-backend build has nothing to toggle, so the menu stays as it was.
		if (computeBackendCount() > 1) {
			QActionGroup* backendGroup = new QActionGroup(this);
			backendGroup->setExclusive(true);

			m_cudaAction = new QAction("CUDA compute", this);
			m_cudaAction->setCheckable(true);
			m_cudaAction->setEnabled(probe.cudaSupported);
			backendGroup->addAction(m_cudaAction);
			connect(m_cudaAction, &QAction::triggered, glw, &GLWidget::useCudaBackend);

			m_vulkanAction = new QAction("Vulkan compute", this);
			m_vulkanAction->setCheckable(true);
			m_vulkanAction->setEnabled(probe.vulkanSupported);
			backendGroup->addAction(m_vulkanAction);
			connect(m_vulkanAction, &QAction::triggered, glw, &GLWidget::useVulkanBackend);

			m_cpuAction = new QAction("CPU (OpenMP)", this);
			m_cpuAction->setCheckable(true);
			m_cpuAction->setEnabled(probe.cpuSupported);
			backendGroup->addAction(m_cpuAction);
			connect(m_cpuAction, &QAction::triggered, glw, &GLWidget::useCpuBackend);

			// Check the backend that will actually run. If the preferred one
			// is unavailable, fall back to the next supported one.
			if (active == ComputeApi::Cuda && probe.cudaSupported)
				m_cudaAction->setChecked(true);
			else if (active == ComputeApi::Vulkan && probe.vulkanSupported)
				m_vulkanAction->setChecked(true);
			else if (active == ComputeApi::Cpu && probe.cpuSupported)
				m_cpuAction->setChecked(true);
			else if (probe.cudaSupported)
				m_cudaAction->setChecked(true);
			else if (probe.vulkanSupported)
				m_vulkanAction->setChecked(true);
			else
				m_cpuAction->setChecked(true);

			m->addSeparator();
			m->addAction(m_cudaAction);
			m->addAction(m_vulkanAction);
			m->addAction(m_cpuAction);

			connect(glw, &GLWidget::backendChanged, this, &window::onBackendChanged);
			connect(glw, &GLWidget::doubleSupportChanged, this, &window::onDoubleSupportChanged);
		}

		// Double precision requires FP64 on the selected backend.
		const bool doubleSupported =
			(active == ComputeApi::Cuda || active == ComputeApi::Cpu)
				? true
				: probe.vulkanDoubleSupported;
		m_doubleAction->setEnabled(doubleSupported);
		if (!doubleSupported)
			m_floatAction->setChecked(true);
	}
	{
		m_hudAction = new QAction("Toggle Hud", this);
		m_hudAction->setShortcut(QKeySequence(Qt::Key_H));
		m_hudAction->setCheckable(true);
		m_hudAction->setChecked(true); // GLWidget shows the HUD by default
		connect(m_hudAction, SIGNAL(triggered()), glw, SLOT(toggleHud()));

		QActionGroup* typeGroup = new QActionGroup(this);
		typeGroup->setExclusive(true);

		m_mandelbrotAction = new QAction("Mandelbrot set", this);
		m_mandelbrotAction->setShortcut(QKeySequence(Qt::Key_M));
		m_mandelbrotAction->setCheckable(true);
		m_mandelbrotAction->setChecked(true); // GLWidget default set
		typeGroup->addAction(m_mandelbrotAction);
		connect(m_mandelbrotAction, SIGNAL(triggered()), glw, SLOT(selectMandelbrot()));

		m_juliaAction = new QAction("Julia set", this);
		m_juliaAction->setShortcut(QKeySequence(Qt::Key_J));
		m_juliaAction->setCheckable(true);
		typeGroup->addAction(m_juliaAction);
		connect(m_juliaAction, SIGNAL(triggered()), glw, SLOT(selectJulia()));

		m_buddhaAction = new QAction("BuddhaBrot", this);
		m_buddhaAction->setShortcut(QKeySequence(Qt::Key_B));
		m_buddhaAction->setCheckable(true);
		typeGroup->addAction(m_buddhaAction);
		connect(m_buddhaAction, SIGNAL(triggered()), glw, SLOT(selectBuddha()));

		m_antiBuddhaAction = new QAction("Anti-BuddhaBrot", this);
		m_antiBuddhaAction->setShortcut(QKeySequence(Qt::Key_A));
		m_antiBuddhaAction->setCheckable(true);
		typeGroup->addAction(m_antiBuddhaAction);
		connect(m_antiBuddhaAction, SIGNAL(triggered()), glw, SLOT(selectAntiBuddha()));

		m_logisticAction = new QAction("LogisticMap", this);
		m_logisticAction->setShortcut(QKeySequence(Qt::Key_L));
		m_logisticAction->setCheckable(true);
		typeGroup->addAction(m_logisticAction);
		connect(m_logisticAction, SIGNAL(triggered()), glw, SLOT(selectLogisticMap()));

		m_resetAction = new QAction("Reset", this);
		m_resetAction->setShortcut(QKeySequence(Qt::Key_R));
		connect(m_resetAction, SIGNAL(triggered()), glw, SLOT(resetVars()));

		m_qualityUpAction = new QAction("Increase quality", this);
		m_qualityUpAction->setShortcuts({
			QKeySequence(Qt::Key_Plus),
			QKeySequence(Qt::Key_Equal),
			QKeySequence(Qt::KeypadModifier | Qt::Key_Plus)});
		connect(m_qualityUpAction, SIGNAL(triggered()), glw, SLOT(increaseQuality()));

		m_qualityDownAction = new QAction("Decrease quality", this);
		m_qualityDownAction->setShortcuts({
			QKeySequence(Qt::Key_Minus),
			QKeySequence(Qt::KeypadModifier | Qt::Key_Minus)});
		connect(m_qualityDownAction, SIGNAL(triggered()), glw, SLOT(decreaseQuality()));

		m_fullScreenAction = new QAction("Full Screen", this);
		m_fullScreenAction->setCheckable(true);
//		m_fullScreenAction->setShortcut(QKeySequence(Qt::Key_F11));
		connect(m_fullScreenAction, SIGNAL(triggered()), this, SLOT(toggleFullScreen()));

		QMenu *m = mb->addMenu("View");
		m->addAction(m_hudAction);
		m->addAction(m_qualityUpAction);
		m->addAction(m_qualityDownAction);
		m->addSeparator();
		m->addAction(m_mandelbrotAction);
		m->addAction(m_juliaAction);
		m->addAction(m_buddhaAction);
		m->addAction(m_antiBuddhaAction);
		m->addAction(m_logisticAction);
		m->addSeparator();
		m->addAction(m_resetAction);
		m->addAction(m_fullScreenAction);
	}

	// The fractal is rendered inside an embedded QWindow (QVulkanWindow), so
	// the usual window-scoped shortcuts would never see the key events.
	for (QAction* action : findChildren<QAction*>()) {
		if (!action->shortcut().isEmpty())
			action->setShortcutContext(Qt::ApplicationShortcut);
	}
}

window::~window() {
}

void window::onBackendChanged(int api) {
	// 0 = CUDA, 1 = Vulkan, 2 = CPU; keep the check mark and availability in
	// sync when the renderer falls back to another backend.
	if (m_cudaAction)
		m_cudaAction->setChecked(api == 0);
	if (m_vulkanAction)
		m_vulkanAction->setChecked(api == 1);
	if (m_cpuAction)
		m_cpuAction->setChecked(api == 2);

	const bool doubleSupported =
		(api == 0 || api == 2) ? true
		                       : probeComputeBackends().vulkanDoubleSupported;
	if (m_doubleAction)
		m_doubleAction->setEnabled(doubleSupported);
	if (!doubleSupported && m_floatAction)
		m_floatAction->setChecked(true);
}

void window::onDoubleSupportChanged(bool supported) {
	if (m_doubleAction)
		m_doubleAction->setEnabled(supported);
	if (!supported && m_floatAction)
		m_floatAction->setChecked(true);
}

void window::toggleFullScreen() {
	if (!isFullScreen()) {
		showFullScreen();
		menuBar()->setHidden(true);
	} else {
		showNormal();
		menuBar()->setHidden(false);
	}
	if (m_fullScreenAction)
		m_fullScreenAction->setChecked(isFullScreen());
}

void window::keyPressEvent(QKeyEvent* event)
{
	if (event->key() == Qt::Key_F10 && isFullScreen()) {
		// F10 shows/hides the standard menu bar in fullscreen.
		menuBar()->setVisible(!menuBar()->isVisible());
		event->accept();
		return;
	}

	// The embedded QVulkanWindow has focus, so Qt's shortcut map does not
	// reliably dispatch widget shortcuts from there. Match them ourselves;
	// key events are forwarded to this window by VulkanWindow.
	const QKeySequence pressed(event->keyCombination());
	if (!pressed.isEmpty()) {
		for (QAction* action : findChildren<QAction*>()) {
			if (action->isEnabled() && !action->shortcut().isEmpty()
					&& action->shortcut() == pressed) {
				action->trigger();
				event->accept();
				return;
			}
		}
	}

	QMainWindow::keyPressEvent(event);
}

void window::keyReleaseEvent(QKeyEvent* event)
{
    QWidget::keyReleaseEvent(event);
	if (event->key() == Qt::Key_F11) {
		toggleFullScreen();
	}
}

