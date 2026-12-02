package gui;

import java.awt.*;
import java.awt.event.*;
import java.util.*;
import java.util.List;
import javax.swing.*;
import javax.swing.border.EmptyBorder;
import rts.*;
import rts.units.Unit;
import rts.units.UnitType;
import rts.units.UnitTypeTable;
import util.Pair;

/**
 * Polished dark-themed RTS Swing window (1160x860) with:
 * - Top HUD bar: player matchup, resources, unit breakdown, cycle timer, Pause/Step, Speed, Fog-of-War, Finish & Export
 * - Center canvas: HumanRTSPanel with panel-local mouse/drag-box/double-click/Shift-click/Ctrl+1..5 controls
 * - Bottom Command Card: selected unit summary + portraits, context-sensitive actions (even for mixed selections), queue slots + toast feedback
 * - Game Over Overlay: Play Again + Finish & Export Strategy buttons (no auto-close)
 */
public class HumanRTSFrame extends JFrame {

    public interface MatchCallbacks {
        void onPlayAgain();
        void onFinishAndExport();
    }

    private GameState gs;
    private HumanRTSController controller;
    private final String opponentName;
    private final MatchCallbacks callbacks;

    private final HumanRTSPanel boardPanel;
    private final JPanel gameOverOverlay;
    private final JLabel gameOverTitle;
    private final JLabel gameOverSubtitle;

    // Top bar labels
    private final JLabel lblMatchup = new JLabel();
    private final JLabel lblResources = new JLabel();
    private final JLabel lblUnitCounts = new JLabel();
    private final JLabel lblCycle = new JLabel();
    private final JButton btnPause = new JButton("Pause (Space)");
    private final JButton btnStep = new JButton("Step +1");
    private final JButton btnSpeedSlow = new JButton("0.5x");
    private final JButton btnSpeedNorm = new JButton("1x");
    private final JButton btnSpeedFast = new JButton("2x");
    private final JToggleButton btnFog = new JToggleButton("Fog: OFF");
    private final JButton btnFinish = new JButton("Finish & Export Strategy");

    // Bottom command card widgets
    private final JLabel lblSelectionSummary = new JLabel("No units selected");
    private final JPanel portraitsPanel = new JPanel(new FlowLayout(FlowLayout.LEFT, 4, 4));
    private final JPanel actionsPanel = new JPanel(new FlowLayout(FlowLayout.LEFT, 6, 4));
    private final JPanel queuePanel = new JPanel(new FlowLayout(FlowLayout.LEFT, 4, 4));
    private final JLabel lblToast = new JLabel("L-Drag: Box | Shift: Toggle | 2xClick: Same Type | R-Click: Order/Rally");

    private volatile boolean paused = false;
    private volatile int periodMs = 100;
    private volatile int stepTokens = 0;
    private volatile boolean matchEnded = false;

    private final Map<Integer, Set<Long>> controlGroups = new HashMap<>();

    public HumanRTSFrame(GameState initialGs, HumanRTSController ctrl, String opponentName, MatchCallbacks callbacks) {
        super("microRTS Human Arena — You (Blue) vs " + opponentName + " (Red)");
        this.gs = initialGs;
        this.controller = ctrl;
        this.opponentName = opponentName;
        this.callbacks = callbacks;

        setSize(1160, 860);
        setMinimumSize(new Dimension(1080, 820));
        setLayout(new BorderLayout());
        getContentPane().setBackground(Color.decode("#0B1120"));
        setDefaultCloseOperation(JFrame.DISPOSE_ON_CLOSE);

        boardPanel = new HumanRTSPanel(gs, controller);
        attachBoardListeners();

        // ── Top HUD Bar ──
        JPanel topBar = new JPanel(new BorderLayout(12, 4));
        topBar.setBackground(Color.decode("#111827"));
        topBar.setBorder(BorderFactory.createCompoundBorder(
            BorderFactory.createMatteBorder(0, 0, 1, 0, Color.decode("#1F2937")),
            new EmptyBorder(8, 12, 8, 12)
        ));

        JPanel leftStats = new JPanel(new FlowLayout(FlowLayout.LEFT, 14, 2));
        leftStats.setOpaque(false);
        styleHudLabel(lblMatchup, "#E2E8F0", Font.BOLD, 13);
        styleHudLabel(lblResources, "#34D399", Font.BOLD, 13);
        styleHudLabel(lblUnitCounts, "#93C5FD", Font.PLAIN, 12);
        styleHudLabel(lblCycle, "#FACC15", Font.BOLD, 13);
        leftStats.add(lblMatchup);
        leftStats.add(lblResources);
        leftStats.add(lblUnitCounts);
        leftStats.add(lblCycle);

        JPanel rightControls = new JPanel(new FlowLayout(FlowLayout.RIGHT, 6, 0));
        rightControls.setOpaque(false);
        styleButton(btnPause, "#1E293B", "#F8FAFC");
        styleButton(btnStep, "#1E293B", "#CBD5E1");
        styleButton(btnSpeedSlow, "#1E293B", "#CBD5E1");
        styleButton(btnSpeedNorm, "#2563EB", "#FFFFFF");
        styleButton(btnSpeedFast, "#1E293B", "#CBD5E1");
        styleButton(btnFog, "#1E293B", "#CBD5E1");
        styleButton(btnFinish, "#059669", "#FFFFFF");

        btnPause.addActionListener(e -> togglePause());
        btnStep.addActionListener(e -> {
            if (paused) stepTokens++;
            boardPanelRequestFocus();
        });
        btnSpeedSlow.addActionListener(e -> setSpeed(200));
        btnSpeedNorm.addActionListener(e -> setSpeed(100));
        btnSpeedFast.addActionListener(e -> setSpeed(50));
        btnFog.addActionListener(e -> {
            boolean on = btnFog.isSelected();
            btnFog.setText(on ? "Fog: ON" : "Fog: OFF");
            boardPanel.setFogOfWar(on);
            boardPanelRequestFocus();
        });
        btnFinish.addActionListener(e -> {
            if (this.callbacks != null) this.callbacks.onFinishAndExport();
        });

        rightControls.add(btnPause);
        rightControls.add(btnStep);
        rightControls.add(btnSpeedSlow);
        rightControls.add(btnSpeedNorm);
        rightControls.add(btnSpeedFast);
        rightControls.add(btnFog);
        rightControls.add(btnFinish);

        topBar.add(leftStats, BorderLayout.WEST);
        topBar.add(rightControls, BorderLayout.EAST);
        add(topBar, BorderLayout.NORTH);

        // ── Center Canvas + Game Over Overlay ──
        JLayeredPane layeredCenter = new JLayeredPane();
        layeredCenter.setLayout(null);
        layeredCenter.setBackground(Color.decode("#0B1120"));

        gameOverOverlay = new JPanel();
        gameOverOverlay.setLayout(new BoxLayout(gameOverOverlay, BoxLayout.Y_AXIS));
        gameOverOverlay.setBackground(new Color(17, 24, 39, 240));
        gameOverOverlay.setBorder(BorderFactory.createCompoundBorder(
            BorderFactory.createLineBorder(Color.decode("#38BDF8"), 2),
            new EmptyBorder(24, 32, 24, 32)
        ));
        gameOverOverlay.setVisible(false);

        gameOverTitle = new JLabel("MATCH COMPLETE");
        gameOverTitle.setAlignmentX(Component.CENTER_ALIGNMENT);
        gameOverTitle.setFont(new Font(Font.SANS_SERIF, Font.BOLD, 24));
        gameOverTitle.setForeground(Color.WHITE);

        gameOverSubtitle = new JLabel("Cycles: 0");
        gameOverSubtitle.setAlignmentX(Component.CENTER_ALIGNMENT);
        gameOverSubtitle.setFont(new Font(Font.MONOSPACED, Font.PLAIN, 13));
        gameOverSubtitle.setForeground(Color.decode("#CBD5E1"));

        JPanel modalBtns = new JPanel(new FlowLayout(FlowLayout.CENTER, 12, 0));
        modalBtns.setOpaque(false);
        JButton btnPlayAgain = new JButton("Play Again");
        JButton btnExport = new JButton("Finish & Export Strategy");
        styleButton(btnPlayAgain, "#2563EB", "#FFFFFF");
        styleButton(btnExport, "#059669", "#FFFFFF");
        btnPlayAgain.addActionListener(e -> {
            if (this.callbacks != null) this.callbacks.onPlayAgain();
        });
        btnExport.addActionListener(e -> {
            if (this.callbacks != null) this.callbacks.onFinishAndExport();
        });
        modalBtns.add(btnPlayAgain);
        modalBtns.add(btnExport);

        gameOverOverlay.add(gameOverTitle);
        gameOverOverlay.add(Box.createVerticalStrut(8));
        gameOverOverlay.add(gameOverSubtitle);
        gameOverOverlay.add(Box.createVerticalStrut(18));
        gameOverOverlay.add(modalBtns);

        layeredCenter.add(boardPanel, JLayeredPane.DEFAULT_LAYER);
        layeredCenter.add(gameOverOverlay, JLayeredPane.POPUP_LAYER);
        layeredCenter.addComponentListener(new ComponentAdapter() {
            @Override
            public void componentResized(ComponentEvent e) {
                int w = layeredCenter.getWidth();
                int h = layeredCenter.getHeight();
                boardPanel.setBounds(0, 0, w, h);
                int mw = 460, mh = 175;
                gameOverOverlay.setBounds((w - mw) / 2, (h - mh) / 2, mw, mh);
            }
        });
        add(layeredCenter, BorderLayout.CENTER);

        // ── Bottom Command Card ──
        JPanel bottomCard = new JPanel(new GridLayout(1, 3, 10, 0));
        bottomCard.setPreferredSize(new Dimension(1140, 148));
        bottomCard.setBackground(Color.decode("#111827"));
        bottomCard.setBorder(BorderFactory.createCompoundBorder(
            BorderFactory.createMatteBorder(1, 0, 0, 0, Color.decode("#1F2937")),
            new EmptyBorder(8, 12, 8, 12)
        ));

        // Left: Selection & portraits
        JPanel selBox = new JPanel(new BorderLayout(4, 4));
        selBox.setOpaque(false);
        styleHudLabel(lblSelectionSummary, "#F8FAFC", Font.BOLD, 12);
        portraitsPanel.setOpaque(false);
        selBox.add(lblSelectionSummary, BorderLayout.NORTH);
        selBox.add(portraitsPanel, BorderLayout.CENTER);

        // Center: Context-sensitive actions
        JPanel actBox = new JPanel(new BorderLayout(4, 4));
        actBox.setOpaque(false);
        JLabel actHdr = new JLabel("Commands & Production");
        styleHudLabel(actHdr, "#94A3B8", Font.BOLD, 11);
        actionsPanel.setOpaque(false);
        actBox.add(actHdr, BorderLayout.NORTH);
        actBox.add(actionsPanel, BorderLayout.CENTER);

        // Right: Queue & Toast feedback
        JPanel rightBox = new JPanel(new BorderLayout(4, 4));
        rightBox.setOpaque(false);
        JLabel qHdr = new JLabel("Production Queue & Status");
        styleHudLabel(qHdr, "#94A3B8", Font.BOLD, 11);
        queuePanel.setOpaque(false);
        styleHudLabel(lblToast, "#FDE047", Font.PLAIN, 11);
        rightBox.add(qHdr, BorderLayout.NORTH);
        rightBox.add(queuePanel, BorderLayout.CENTER);
        rightBox.add(lblToast, BorderLayout.SOUTH);

        bottomCard.add(selBox);
        bottomCard.add(actBox);
        bottomCard.add(rightBox);
        add(bottomCard, BorderLayout.SOUTH);

        refreshHud();
        setLocationRelativeTo(null);
        setVisible(true);
        boardPanelRequestFocus();
    }

    private void boardPanelRequestFocus() {
        SwingUtilities.invokeLater(boardPanel::requestFocusInWindow);
    }

    private void styleHudLabel(JLabel lbl, String hex, int style, int size) {
        lbl.setForeground(Color.decode(hex));
        lbl.setFont(new Font(Font.SANS_SERIF, style, size));
    }

    private void styleButton(AbstractButton b, String bgHex, String fgHex) {
        b.setBackground(Color.decode(bgHex));
        b.setForeground(Color.decode(fgHex));
        b.setFocusPainted(false);
        b.setFont(new Font(Font.SANS_SERIF, Font.BOLD, 11));
        b.setBorder(BorderFactory.createCompoundBorder(
            BorderFactory.createLineBorder(Color.decode("#334155")),
            new EmptyBorder(5, 9, 5, 9)
        ));
        b.setCursor(Cursor.getPredefinedCursor(Cursor.HAND_CURSOR));
    }

    public boolean isPaused() {
        return paused;
    }

    public int getPeriodMs() {
        return periodMs;
    }

    public boolean consumeStepToken() {
        if (stepTokens > 0) {
            stepTokens--;
            return true;
        }
        return false;
    }

    public void togglePause() {
        paused = !paused;
        btnPause.setText(paused ? "Resume (Space)" : "Pause (Space)");
        btnPause.setBackground(Color.decode(paused ? "#D97706" : "#1E293B"));
        boardPanelRequestFocus();
    }

    public void setSpeed(int ms) {
        periodMs = ms;
        btnSpeedSlow.setBackground(Color.decode(ms >= 180 ? "#2563EB" : "#1E293B"));
        btnSpeedNorm.setBackground(Color.decode(ms == 100 ? "#2563EB" : "#1E293B"));
        btnSpeedFast.setBackground(Color.decode(ms <= 60 ? "#2563EB" : "#1E293B"));
        boardPanelRequestFocus();
    }

    public synchronized void resetForNewMatch(GameState newGs, HumanRTSController newCtrl) {
        this.gs = newGs;
        this.controller = newCtrl;
        this.matchEnded = false;
        this.paused = false;
        this.stepTokens = 0;
        this.controlGroups.clear();
        boardPanel.setGameState(newGs);
        boardPanel.setController(newCtrl);
        boardPanel.setSelectedUnitIds(Collections.emptyList());
        boardPanel.setCommandMode(HumanRTSPanel.CommandMode.NORMAL);
        gameOverOverlay.setVisible(false);
        btnPause.setText("Pause (Space)");
        btnPause.setBackground(Color.decode("#1E293B"));
        refreshHud();
        boardPanelRequestFocus();
    }

    public void showGameOver(int winner, int cycles) {
        matchEnded = true;
        SwingUtilities.invokeLater(() -> {
            PhysicalGameState pgs = gs.getPhysicalGameState();
            int p0Alive = 0, p1Alive = 0;
            for (Unit u : pgs.getUnits()) {
                if (u.getPlayer() == 0) p0Alive++;
                else if (u.getPlayer() == 1) p1Alive++;
            }
            if (winner == 0) {
                gameOverTitle.setText("VICTORY!");
                gameOverTitle.setForeground(Color.decode("#34D399"));
            } else if (winner == 1) {
                gameOverTitle.setText("DEFEAT");
                gameOverTitle.setForeground(Color.decode("#FB7185"));
            } else {
                gameOverTitle.setText("DRAW / TIME CAP");
                gameOverTitle.setForeground(Color.decode("#FACC15"));
            }
            gameOverSubtitle.setText(String.format("Cycles: %d  |  Your Units: %d  |  Enemy Units: %d", cycles, p0Alive, p1Alive));
            gameOverOverlay.setVisible(true);
            gameOverOverlay.revalidate();
            gameOverOverlay.repaint();
        });
    }

    public void refreshHud() {
        SwingUtilities.invokeLater(() -> {
            if (gs == null) return;
            PhysicalGameState pgs = gs.getPhysicalGameState();
            Player p0 = gs.getPlayer(0);

            int w = 0, l = 0, h = 0, r = 0, b = 0, k = 0;
            for (Unit u : pgs.getUnits()) {
                if (u.getPlayer() != 0) continue;
                switch (u.getType().name) {
                    case "Worker": w++; break;
                    case "Light": l++; break;
                    case "Heavy": h++; break;
                    case "Ranged": r++; break;
                    case "Base": b++; break;
                    case "Barracks": k++; break;
                }
            }
            lblMatchup.setText("You (Blue) vs " + opponentName + " (Red)");
            lblResources.setText("Res: " + (p0 != null ? p0.getResources() : 0));
            lblUnitCounts.setText(String.format("W:%d  L:%d  H:%d  R:%d  Base:%d  Bar:%d", w, l, h, r, b, k));
            lblCycle.setText("Cycle: " + gs.getTime());

            String toast = controller != null ? controller.getToast() : "";
            if (!toast.isEmpty()) {
                lblToast.setText(toast);
                lblToast.setForeground(Color.decode("#FACC15"));
            } else {
                lblToast.setText("L-Drag: Box | Shift: Toggle | 2xClick: Same Type | R-Click: Order/Rally");
                lblToast.setForeground(Color.decode("#94A3B8"));
            }

            rebuildCommandCard();
            boardPanel.repaint();
        });
    }

    private List<Unit> getSelectedFriendlyUnits() {
        PhysicalGameState pgs = gs.getPhysicalGameState();
        List<Unit> out = new ArrayList<>();
        Set<Long> aliveSel = new LinkedHashSet<>();
        for (Long id : boardPanel.getSelectedUnitIds()) {
            Unit u = gs.getUnit(id);
            if (u != null && u.getPlayer() == 0 && pgs.getUnits().contains(u)) {
                out.add(u);
                aliveSel.add(id);
            }
        }
        if (aliveSel.size() != boardPanel.getSelectedUnitIds().size()) {
            boardPanel.setSelectedUnitIds(aliveSel);
        }
        return out;
    }

    private void rebuildCommandCard() {
        List<Unit> sel = getSelectedFriendlyUnits();
        portraitsPanel.removeAll();
        actionsPanel.removeAll();
        queuePanel.removeAll();

        if (sel.isEmpty()) {
            lblSelectionSummary.setText("No units selected — Click or drag-box Blue units");
            portraitsPanel.revalidate();
            actionsPanel.revalidate();
            queuePanel.revalidate();
            portraitsPanel.repaint();
            actionsPanel.repaint();
            queuePanel.repaint();
            return;
        }

        boolean hasBase = false, hasBarracks = false, hasWorker = false, hasMobile = false;
        for (Unit u : sel) {
            String tn = u.getType().name;
            if (tn.equals("Base")) hasBase = true;
            else if (tn.equals("Barracks")) hasBarracks = true;
            else if (tn.equals("Worker")) hasWorker = true;
            if (u.getType().canMove) hasMobile = true;
        }

        if (sel.size() == 1) {
            Unit u = sel.get(0);
            HumanRTSController.UnitOrder ord = controller.getOrderSnapshot(u.getID());
            String stLabel = (ord != null) ? " [" + ord.stance.name() + "]" : "";
            lblSelectionSummary.setText(u.getType().name + " #" + u.getID() + " (HP " + u.getHitPoints() + "/" + u.getMaxHitPoints() + ")" + stLabel);
        } else {
            lblSelectionSummary.setText(sel.size() + " units selected (mixed commands preserved)");
        }

        int shown = 0;
        for (Unit u : sel) {
            if (shown >= 10) {
                JLabel more = new JLabel("+" + (sel.size() - shown) + " more");
                styleHudLabel(more, "#94A3B8", Font.PLAIN, 11);
                portraitsPanel.add(more);
                break;
            }
            JButton chip = new JButton(u.getType().name.substring(0, 1) + " " + u.getHitPoints() + "hp");
            styleButton(chip, "#1E293B", "#E2E8F0");
            chip.addActionListener(e -> {
                boardPanel.setSelectedUnitIds(Collections.singletonList(u.getID()));
                refreshHud();
                boardPanelRequestFocus();
            });
            portraitsPanel.add(chip);
            shown++;
        }

        UnitTypeTable utt = gs.getUnitTypeTable();
        if (hasBase) {
            addCmdButton("[W] Worker (1)", "#0284C7", () -> queueOnSelectedType("Base", utt.getUnitType("Worker")));
        }
        if (hasBarracks) {
            addCmdButton("[L] Light (2)", "#4F46E5", () -> queueOnSelectedType("Barracks", utt.getUnitType("Light")));
            addCmdButton("[H] Heavy (2)", "#D97706", () -> queueOnSelectedType("Barracks", utt.getUnitType("Heavy")));
            addCmdButton("[R] Ranged (2)", "#0D9488", () -> queueOnSelectedType("Barracks", utt.getUnitType("Ranged")));
        }
        if (hasWorker) {
            addCmdButton("[B] Build Base (10)", "#B45309", () -> boardPanel.setCommandMode(HumanRTSPanel.CommandMode.BUILD_BASE));
            addCmdButton("[K] Build Barracks (5)", "#B45309", () -> boardPanel.setCommandMode(HumanRTSPanel.CommandMode.BUILD_BARRACKS));
            addCmdButton("[G] Harvest", "#059669", () -> {
                for (Unit u : getSelectedFriendlyUnits()) {
                    if (u.getType().canHarvest) controller.issueHarvest(u, null, gs);
                }
                refreshHud();
            });
        }
        if (hasMobile) {
            addCmdButton("[A] Attack-Move", "#DC2626", () -> boardPanel.setCommandMode(HumanRTSPanel.CommandMode.ATTACK_MOVE));
            addCmdButton("[P] Patrol", "#7C3AED", () -> boardPanel.setCommandMode(HumanRTSPanel.CommandMode.PATROL));
            addCmdButton("[H] Hold", "#475569", () -> {
                for (Unit u : getSelectedFriendlyUnits()) {
                    if (u.getType().canMove) controller.issueHold(u);
                }
                refreshHud();
            });
            addCmdButton("[S] Stop", "#334155", () -> {
                for (Unit u : getSelectedFriendlyUnits()) controller.issueStop(u);
                refreshHud();
            });
        }

        // Production queue display for first selected building
        Unit bldg = null;
        for (Unit u : sel) {
            if (!u.getType().canMove) { bldg = u; break; }
        }
        if (bldg != null) {
            final long bid = bldg.getID();
            List<UnitType> q = controller.getQueueSnapshot(bid);
            if (q.isEmpty()) {
                JLabel emptyLbl = new JLabel(bldg.getType().name + " queue empty (up to 5)");
                styleHudLabel(emptyLbl, "#64748B", Font.PLAIN, 11);
                queuePanel.add(emptyLbl);
            } else {
                for (int i = 0; i < q.size(); i++) {
                    final int idx = i;
                    JButton qBtn = new JButton((i + 1) + ". " + q.get(i).name + " ×");
                    styleButton(qBtn, "#312E81", "#E0E7FF");
                    qBtn.setToolTipText("Click to cancel queued unit");
                    qBtn.addActionListener(e -> {
                        controller.cancelQueueAt(bid, idx);
                        refreshHud();
                        boardPanelRequestFocus();
                    });
                    queuePanel.add(qBtn);
                }
            }
        } else {
            JLabel hint = new JLabel("Select a Base/Barracks to view queue & rally");
            styleHudLabel(hint, "#64748B", Font.PLAIN, 11);
            queuePanel.add(hint);
        }

        portraitsPanel.revalidate();
        actionsPanel.revalidate();
        queuePanel.revalidate();
        portraitsPanel.repaint();
        actionsPanel.repaint();
        queuePanel.repaint();
    }

    private void addCmdButton(String label, String bgHex, Runnable action) {
        JButton b = new JButton(label);
        styleButton(b, bgHex, "#FFFFFF");
        b.addActionListener(e -> {
            action.run();
            boardPanelRequestFocus();
        });
        actionsPanel.add(b);
    }

    private void queueOnSelectedType(String buildingTypeName, UnitType produceType) {
        if (produceType == null) return;
        for (Unit u : getSelectedFriendlyUnits()) {
            if (u.getType().name.equals(buildingTypeName)) {
                controller.queueTrain(u, produceType, gs);
            }
        }
        refreshHud();
    }

    // ────────────────────────────────────────────────────────────────
    //  Mouse & Keyboard Input (Panel-local coordinates, bug-free)
    // ────────────────────────────────────────────────────────────────

    private void attachBoardListeners() {
        MouseAdapter ma = new MouseAdapter() {
            int pressX = -1, pressY = -1;
            boolean dragging = false;

            @Override
            public void mousePressed(MouseEvent e) {
                boardPanelRequestFocus();
                if (SwingUtilities.isLeftMouseButton(e)) {
                    pressX = e.getX();
                    pressY = e.getY();
                    dragging = false;
                }
            }

            @Override
            public void mouseDragged(MouseEvent e) {
                if (SwingUtilities.isLeftMouseButton(e) && pressX >= 0) {
                    if (Math.abs(e.getX() - pressX) > 4 || Math.abs(e.getY() - pressY) > 4) {
                        dragging = true;
                        boardPanel.setDragBox(pressX, pressY, e.getX(), e.getY());
                    }
                }
            }

            @Override
            public void mouseReleased(MouseEvent e) {
                if (SwingUtilities.isLeftMouseButton(e)) {
                    if (dragging) {
                        Pair<Integer, Integer> c0 = boardPanel.getCellBounded(Math.min(pressX, e.getX()), Math.min(pressY, e.getY()));
                        Pair<Integer, Integer> c1 = boardPanel.getCellBounded(Math.max(pressX, e.getX()), Math.max(pressY, e.getY()));
                        boardPanel.clearDragBox();
                        if (c0 != null && c1 != null) {
                            Set<Long> nextSel = e.isShiftDown() ? new LinkedHashSet<>(boardPanel.getSelectedUnitIds()) : new LinkedHashSet<>();
                            for (Unit u : gs.getPhysicalGameState().getUnits()) {
                                if (u.getPlayer() == 0 && u.getX() >= c0.m_a && u.getX() <= c1.m_a && u.getY() >= c0.m_b && u.getY() <= c1.m_b) {
                                    nextSel.add(u.getID());
                                }
                            }
                            boardPanel.setSelectedUnitIds(nextSel);
                            boardPanel.setCommandMode(HumanRTSPanel.CommandMode.NORMAL);
                            refreshHud();
                        }
                    } else {
                        handleLeftClick(e);
                    }
                    pressX = pressY = -1;
                    dragging = false;
                } else if (SwingUtilities.isRightMouseButton(e)) {
                    handleRightClick(e);
                }
            }

            @Override
            public void mouseMoved(MouseEvent e) {
                Pair<Integer, Integer> cell = boardPanel.getCellAt(e.getX(), e.getY());
                if (cell != null) boardPanel.setHoverCell(cell.m_a, cell.m_b);
                else boardPanel.setHoverCell(-1, -1);
            }
        };
        boardPanel.addMouseListener(ma);
        boardPanel.addMouseMotionListener(ma);

        boardPanel.addKeyListener(new KeyAdapter() {
            @Override
            public void keyPressed(KeyEvent e) {
                handleKeyPress(e);
            }
        });
    }

    private void handleLeftClick(MouseEvent e) {
        if (matchEnded) return;
        Pair<Integer, Integer> cell = boardPanel.getCellAt(e.getX(), e.getY());
        if (cell == null) return;
        int cx = cell.m_a, cy = cell.m_b;
        PhysicalGameState pgs = gs.getPhysicalGameState();
        Unit clicked = pgs.getUnitAt(cx, cy);
        HumanRTSPanel.CommandMode mode = boardPanel.getCommandMode();

        if (mode == HumanRTSPanel.CommandMode.BUILD_BASE || mode == HumanRTSPanel.CommandMode.BUILD_BARRACKS) {
            String typeName = mode == HumanRTSPanel.CommandMode.BUILD_BASE ? "Base" : "Barracks";
            UnitType bt = gs.getUnitTypeTable().getUnitType(typeName);
            Unit worker = null;
            for (Unit u : getSelectedFriendlyUnits()) {
                if (u.getType().canMove && u.getType().canHarvest) {
                    worker = u;
                    break;
                }
            }
            if (worker != null && bt != null) {
                controller.issueSmartBuild(worker, bt, cx, cy, gs);
            }
            boardPanel.setCommandMode(HumanRTSPanel.CommandMode.NORMAL);
            refreshHud();
            return;
        }

        if (mode == HumanRTSPanel.CommandMode.ATTACK_MOVE) {
            for (Unit u : getSelectedFriendlyUnits()) {
                if (u.getType().canMove) controller.issueAttackMove(u, cx, cy);
            }
            boardPanel.setCommandMode(HumanRTSPanel.CommandMode.NORMAL);
            refreshHud();
            return;
        }

        if (mode == HumanRTSPanel.CommandMode.PATROL) {
            for (Unit u : getSelectedFriendlyUnits()) {
                if (u.getType().canMove) controller.issuePatrol(u, cx, cy);
            }
            boardPanel.setCommandMode(HumanRTSPanel.CommandMode.NORMAL);
            refreshHud();
            return;
        }

        if (clicked != null && clicked.getPlayer() == 0) {
            if (e.getClickCount() >= 2) {
                // Double-click selects all visible friendly units of same UnitType
                Set<Long> sameType = new LinkedHashSet<>();
                for (Unit u : pgs.getUnits()) {
                    if (u.getPlayer() == 0 && u.getType() == clicked.getType()) {
                        sameType.add(u.getID());
                    }
                }
                boardPanel.setSelectedUnitIds(sameType);
                controller.setToast("Selected all " + sameType.size() + " " + clicked.getType().name + " units");
            } else if (e.isShiftDown()) {
                Set<Long> cur = new LinkedHashSet<>(boardPanel.getSelectedUnitIds());
                if (cur.contains(clicked.getID())) cur.remove(clicked.getID());
                else cur.add(clicked.getID());
                boardPanel.setSelectedUnitIds(cur);
            } else {
                boardPanel.setSelectedUnitIds(Collections.singletonList(clicked.getID()));
            }
        } else if (!e.isShiftDown()) {
            boardPanel.setSelectedUnitIds(Collections.emptyList());
        }
        refreshHud();
    }

    private void handleRightClick(MouseEvent e) {
        if (matchEnded) return;
        Pair<Integer, Integer> cell = boardPanel.getCellAt(e.getX(), e.getY());
        if (cell == null) return;
        int cx = cell.m_a, cy = cell.m_b;
        PhysicalGameState pgs = gs.getPhysicalGameState();
        Unit target = pgs.getUnitAt(cx, cy);
        List<Unit> sel = getSelectedFriendlyUnits();
        if (sel.isEmpty()) return;

        HumanRTSPanel.CommandMode mode = boardPanel.getCommandMode();
        if (mode == HumanRTSPanel.CommandMode.ATTACK_MOVE) {
            for (Unit u : sel) {
                if (u.getType().canMove) controller.issueAttackMove(u, cx, cy);
            }
            boardPanel.setCommandMode(HumanRTSPanel.CommandMode.NORMAL);
            refreshHud();
            return;
        }
        if (mode == HumanRTSPanel.CommandMode.PATROL) {
            for (Unit u : sel) {
                if (u.getType().canMove) controller.issuePatrol(u, cx, cy);
            }
            boardPanel.setCommandMode(HumanRTSPanel.CommandMode.NORMAL);
            refreshHud();
            return;
        }
        if (mode == HumanRTSPanel.CommandMode.BUILD_BASE || mode == HumanRTSPanel.CommandMode.BUILD_BARRACKS) {
            boardPanel.setCommandMode(HumanRTSPanel.CommandMode.NORMAL);
            refreshHud();
            return;
        }

        // Apply Rally Points for selected buildings, and Move/Attack/Harvest for mobile units
        for (Unit u : sel) {
            if (!u.getType().canMove) {
                controller.setBuildingRally(u, cx, cy, target);
            } else if (target != null && target.getPlayer() >= 0 && target.getPlayer() != 0 && u.getType().canAttack) {
                controller.issueAttackTarget(u, target);
            } else if (target != null && target.getType().isResource && u.getType().canHarvest) {
                controller.issueHarvest(u, target, gs);
            } else {
                controller.issueMove(u, cx, cy, gs);
            }
        }
        refreshHud();
    }

    private void handleKeyPress(KeyEvent e) {
        int code = e.getKeyCode();
        if (code == KeyEvent.VK_SPACE) {
            togglePause();
            return;
        }
        if (code == KeyEvent.VK_ESCAPE) {
            boardPanel.setCommandMode(HumanRTSPanel.CommandMode.NORMAL);
            refreshHud();
            return;
        }

        // Control Groups 1..5
        if (code >= KeyEvent.VK_1 && code <= KeyEvent.VK_5) {
            int grp = (code - KeyEvent.VK_0);
            if (e.isControlDown()) {
                Set<Long> ids = new LinkedHashSet<>(boardPanel.getSelectedUnitIds());
                controlGroups.put(grp, ids);
                controller.setToast("Saved Control Group " + grp + " (" + ids.size() + " units)");
                refreshHud();
            } else {
                Set<Long> ids = controlGroups.get(grp);
                if (ids != null) {
                    boardPanel.setSelectedUnitIds(ids);
                    refreshHud();
                }
            }
            return;
        }

        List<Unit> sel = getSelectedFriendlyUnits();
        if (sel.isEmpty()) return;

        UnitTypeTable utt = gs.getUnitTypeTable();
        char ch = Character.toLowerCase(e.getKeyChar());
        if (ch == 'w') {
            queueOnSelectedType("Base", utt.getUnitType("Worker"));
        } else if (ch == 'l') {
            queueOnSelectedType("Barracks", utt.getUnitType("Light"));
        } else if (ch == 'r') {
            queueOnSelectedType("Barracks", utt.getUnitType("Ranged"));
        } else if (ch == 'b') {
            for (Unit u : sel) {
                if (u.getType().canHarvest) {
                    boardPanel.setCommandMode(HumanRTSPanel.CommandMode.BUILD_BASE);
                    break;
                }
            }
        } else if (ch == 'k') {
            for (Unit u : sel) {
                if (u.getType().canHarvest) {
                    boardPanel.setCommandMode(HumanRTSPanel.CommandMode.BUILD_BARRACKS);
                    break;
                }
            }
        } else if (ch == 'g') {
            for (Unit u : sel) {
                if (u.getType().canHarvest) controller.issueHarvest(u, null, gs);
            }
            refreshHud();
        } else if (ch == 'a') {
            for (Unit u : sel) {
                if (u.getType().canMove) {
                    boardPanel.setCommandMode(HumanRTSPanel.CommandMode.ATTACK_MOVE);
                    break;
                }
            }
        } else if (ch == 'p') {
            for (Unit u : sel) {
                if (u.getType().canMove) {
                    boardPanel.setCommandMode(HumanRTSPanel.CommandMode.PATROL);
                    break;
                }
            }
        } else if (ch == 's') {
            for (Unit u : sel) controller.issueStop(u);
            boardPanel.setCommandMode(HumanRTSPanel.CommandMode.NORMAL);
            refreshHud();
        } else if (ch == 'h') {
            boolean didBarracks = false;
            for (Unit u : sel) {
                if (u.getType().name.equals("Barracks")) {
                    controller.queueTrain(u, utt.getUnitType("Heavy"), gs);
                    didBarracks = true;
                }
            }
            if (!didBarracks) {
                for (Unit u : sel) {
                    if (u.getType().canMove) controller.issueHold(u);
                }
            }
            refreshHud();
        }
    }
}
