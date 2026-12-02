package gui;

import java.awt.*;
import java.util.*;
import java.util.List;
import javax.swing.JPanel;
import rts.*;
import rts.units.Unit;
import rts.units.UnitType;
import util.Pair;

/**
 * Dark-themed interactive RTS map canvas with crisp scaling for 16x16 and 32x32 maps,
 * build placement ghost preview, drag-box selection, order/rally overlays,
 * production queue badges, and Fog-of-War support.
 */
public class HumanRTSPanel extends JPanel {

    public enum CommandMode {
        NORMAL, ATTACK_MOVE, PATROL, BUILD_BASE, BUILD_BARRACKS
    }

    private GameState gs;
    private HumanRTSController controller;
    private final int playerId = 0;

    private final Set<Long> selectedUnitIds = new LinkedHashSet<>();
    private CommandMode commandMode = CommandMode.NORMAL;
    private boolean fogOfWar = false;
    private PartiallyObservableGameState pogs = null;

    // Drag selection box (panel-local coordinates)
    private int dragStartX = -1, dragStartY = -1;
    private int dragCurrX = -1, dragCurrY = -1;

    // Hover tile for build preview & tactical cursor
    private int hoverCellX = -1, hoverCellY = -1;

    // Cached layout metrics from last paint
    private int lastStartX = 0;
    private int lastStartY = 0;
    private int lastGrid = 20;

    public HumanRTSPanel(GameState gs, HumanRTSController controller) {
        this.gs = gs;
        this.controller = controller;
        setBackground(Color.decode("#0B1120"));
        setFocusable(true);
    }

    public synchronized void setGameState(GameState gs) {
        this.gs = gs;
        if (gs != null && fogOfWar) {
            this.pogs = new PartiallyObservableGameState(gs, playerId);
        }
    }

    public void setController(HumanRTSController controller) {
        this.controller = controller;
    }

    public synchronized void setSelectedUnitIds(Collection<Long> ids) {
        selectedUnitIds.clear();
        selectedUnitIds.addAll(ids);
    }

    public synchronized List<Long> getSelectedUnitIds() {
        return new ArrayList<>(selectedUnitIds);
    }

    public void setCommandMode(CommandMode mode) {
        this.commandMode = mode;
        repaint();
    }

    public CommandMode getCommandMode() {
        return commandMode;
    }

    public synchronized void setFogOfWar(boolean enabled) {
        this.fogOfWar = enabled;
        if (enabled && gs != null) {
            this.pogs = new PartiallyObservableGameState(gs, playerId);
        }
        repaint();
    }

    public boolean isFogOfWar() {
        return fogOfWar;
    }

    public void setDragBox(int x0, int y0, int x1, int y1) {
        this.dragStartX = x0;
        this.dragStartY = y0;
        this.dragCurrX = x1;
        this.dragCurrY = y1;
        repaint();
    }

    public void clearDragBox() {
        this.dragStartX = -1;
        this.dragStartY = -1;
        this.dragCurrX = -1;
        this.dragCurrY = -1;
        repaint();
    }

    public void setHoverCell(int cx, int cy) {
        if (this.hoverCellX != cx || this.hoverCellY != cy) {
            this.hoverCellX = cx;
            this.hoverCellY = cy;
            repaint();
        }
    }

    public Pair<Integer, Integer> getCellAt(int px, int py) {
        if (gs == null || lastGrid <= 0) return null;
        if (px < lastStartX || py < lastStartY) return null;
        int cx = (px - lastStartX) / lastGrid;
        int cy = (py - lastStartY) / lastGrid;
        PhysicalGameState pgs = gs.getPhysicalGameState();
        if (cx < 0 || cy < 0 || cx >= pgs.getWidth() || cy >= pgs.getHeight()) return null;
        return new Pair<>(cx, cy);
    }

    public Pair<Integer, Integer> getCellBounded(int px, int py) {
        if (gs == null || lastGrid <= 0) return null;
        PhysicalGameState pgs = gs.getPhysicalGameState();
        int cx = Math.max(0, Math.min(pgs.getWidth() - 1, (px - lastStartX) / lastGrid));
        int cy = Math.max(0, Math.min(pgs.getHeight() - 1, (py - lastStartY) / lastGrid));
        return new Pair<>(cx, cy);
    }

    @Override
    protected void paintComponent(Graphics g) {
        super.paintComponent(g);
        GameState state;
        synchronized (this) {
            state = this.gs;
        }
        if (state == null) return;

        Graphics2D g2 = (Graphics2D) g.create();
        g2.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON);

        PhysicalGameState pgs = state.getPhysicalGameState();
        int mapW = pgs.getWidth();
        int mapH = pgs.getHeight();
        int pw = Math.max(200, getWidth());
        int ph = Math.max(200, getHeight());

        int grid = Math.max(10, Math.min((pw - 24) / mapW, (ph - 24) / mapH));
        int boardW = grid * mapW;
        int boardH = grid * mapH;
        int startX = (pw - boardW) / 2;
        int startY = (ph - boardH) / 2;
        this.lastStartX = startX;
        this.lastStartY = startY;
        this.lastGrid = grid;

        if (fogOfWar && (pogs == null || pogs.getTime() != state.getTime())) {
            pogs = new PartiallyObservableGameState(state, playerId);
        }

        // Draw board tiles
        for (int y = 0; y < mapH; y++) {
            for (int x = 0; x < mapW; x++) {
                int tx = startX + x * grid;
                int ty = startY + y * grid;
                boolean isWall = pgs.getTerrain(x, y) == PhysicalGameState.TERRAIN_WALL;
                boolean visible = !fogOfWar || (pogs != null && pogs.observable(x, y));

                if (isWall) {
                    g2.setColor(visible ? Color.decode("#475569") : Color.decode("#1E293B"));
                } else if (!visible) {
                    g2.setColor(Color.decode("#060A13"));
                } else {
                    g2.setColor((x + y) % 2 == 0 ? Color.decode("#0F172A") : Color.decode("#131D33"));
                }
                g2.fillRect(tx, ty, grid, grid);
                g2.setColor(Color.decode("#1E293B"));
                g2.drawRect(tx, ty, grid, grid);
            }
        }

        // Draw unit order & rally overlays underneath units
        List<Unit> unitsCopy;
        synchronized (state) {
            unitsCopy = new ArrayList<>(pgs.getUnits());
        }

        if (controller != null) {
            for (Unit u : unitsCopy) {
                if (u.getPlayer() != playerId) continue;
                boolean isSel = selectedUnitIds.contains(u.getID());

                // Building Rally Point line
                if (!u.getType().canMove && isSel) {
                    HumanRTSController.RallyPoint rp = controller.getRallyPoint(u.getID());
                    if (rp != null) {
                        int x1 = startX + u.getX() * grid + grid / 2;
                        int y1 = startY + u.getY() * grid + grid / 2;
                        int x2 = startX + rp.x * grid + grid / 2;
                        int y2 = startY + rp.y * grid + grid / 2;
                        g2.setColor(rp.targetUnitId >= 0 ? Color.decode("#34D399") : Color.decode("#FACC15"));
                        g2.setStroke(new BasicStroke(1.6f, BasicStroke.CAP_ROUND, BasicStroke.JOIN_ROUND, 0, new float[]{5f, 4f}, 0));
                        g2.drawLine(x1, y1, x2, y2);
                        g2.setStroke(new BasicStroke(1.8f));
                        g2.drawOval(x2 - 4, y2 - 4, 8, 8);
                    }
                }

                // Active tactical order marker for selected (or attacking/building) friendly units
                HumanRTSController.UnitOrder ord = controller.getOrderSnapshot(u.getID());
                if (ord != null && (isSel || ord.stance == HumanRTSController.Stance.ATTACK_MOVE || ord.stance == HumanRTSController.Stance.BUILD)) {
                    int x1 = startX + u.getX() * grid + grid / 2;
                    int y1 = startY + u.getY() * grid + grid / 2;
                    if (ord.stance == HumanRTSController.Stance.MOVE) {
                        int x2 = startX + ord.tx * grid + grid / 2;
                        int y2 = startY + ord.ty * grid + grid / 2;
                        g2.setColor(new Color(56, 189, 248, 170));
                        g2.setStroke(new BasicStroke(1.4f, BasicStroke.CAP_ROUND, BasicStroke.JOIN_ROUND, 0, new float[]{4f, 4f}, 0));
                        g2.drawLine(x1, y1, x2, y2);
                        g2.fillOval(x2 - 3, y2 - 3, 6, 6);
                    } else if (ord.stance == HumanRTSController.Stance.ATTACK_MOVE) {
                        int x2 = startX + ord.tx * grid + grid / 2;
                        int y2 = startY + ord.ty * grid + grid / 2;
                        g2.setColor(new Color(249, 115, 22, 190));
                        g2.setStroke(new BasicStroke(1.6f, BasicStroke.CAP_ROUND, BasicStroke.JOIN_ROUND, 0, new float[]{4f, 3f}, 0));
                        g2.drawLine(x1, y1, x2, y2);
                        g2.drawRect(x2 - 4, y2 - 4, 8, 8);
                    } else if (ord.stance == HumanRTSController.Stance.PATROL) {
                        int x2 = startX + ord.tx * grid + grid / 2;
                        int y2 = startY + ord.ty * grid + grid / 2;
                        g2.setColor(new Color(167, 139, 250, 185));
                        g2.setStroke(new BasicStroke(1.4f, BasicStroke.CAP_ROUND, BasicStroke.JOIN_ROUND, 0, new float[]{3f, 3f}, 0));
                        g2.drawLine(x1, y1, x2, y2);
                        g2.drawOval(x2 - 4, y2 - 4, 8, 8);
                    } else if (ord.stance == HumanRTSController.Stance.BUILD && ord.buildX >= 0) {
                        int bx = startX + ord.buildX * grid;
                        int by = startY + ord.buildY * grid;
                        g2.setColor(new Color(250, 204, 21, 160));
                        g2.setStroke(new BasicStroke(1.8f));
                        g2.drawRect(bx + 2, by + 2, grid - 4, grid - 4);
                    }
                }
            }
        }
        g2.setStroke(new BasicStroke(1f));

        // Draw units
        for (Unit u : unitsCopy) {
            if (fogOfWar && u.getPlayer() != playerId && pogs != null && !pogs.observable(u.getX(), u.getY())) {
                continue;
            }
            int ux = startX + u.getX() * grid;
            int uy = startY + u.getY() * grid;
            boolean isSel = selectedUnitIds.contains(u.getID());

            String tName = u.getType().name;
            Color fillColor;
            Color borderColor;
            if (tName.equals("Resource")) {
                fillColor = Color.decode("#10B981");
                borderColor = Color.decode("#065F46");
            } else if (u.getPlayer() == 0) {
                borderColor = Color.decode("#93C5FD");
                switch (tName) {
                    case "Base": fillColor = Color.decode("#1D4ED8"); break;
                    case "Barracks": fillColor = Color.decode("#4338CA"); break;
                    case "Worker": fillColor = Color.decode("#0284C7"); break;
                    case "Light": fillColor = Color.decode("#38BDF8"); break;
                    case "Heavy": fillColor = Color.decode("#F59E0B"); break;
                    case "Ranged": fillColor = Color.decode("#2DD4BF"); break;
                    default: fillColor = Color.decode("#3B82F6"); break;
                }
            } else {
                borderColor = Color.decode("#FDA4AF");
                switch (tName) {
                    case "Base": fillColor = Color.decode("#B91C1C"); break;
                    case "Barracks": fillColor = Color.decode("#9F1239"); break;
                    case "Worker": fillColor = Color.decode("#E11D48"); break;
                    case "Light": fillColor = Color.decode("#FB7185"); break;
                    case "Heavy": fillColor = Color.decode("#F97316"); break;
                    case "Ranged": fillColor = Color.decode("#EC4899"); break;
                    default: fillColor = Color.decode("#EF4444"); break;
                }
            }

            int pad = tName.equals("Worker") ? Math.max(3, grid / 5) : (tName.equals("Base") || tName.equals("Barracks")) ? 2 : Math.max(2, grid / 7);
            int size = Math.max(6, grid - pad * 2);

            if (!u.getType().canMove) {
                g2.setColor(fillColor);
                g2.fillRoundRect(ux + pad, uy + pad, size, size, 5, 5);
                g2.setColor(isSel ? Color.decode("#FACC15") : borderColor);
                g2.setStroke(new BasicStroke(isSel ? 2.4f : 1.4f));
                g2.drawRoundRect(ux + pad, uy + pad, size, size, 5, 5);
            } else {
                g2.setColor(fillColor);
                g2.fillOval(ux + pad, uy + pad, size, size);
                g2.setColor(isSel ? Color.decode("#FACC15") : borderColor);
                g2.setStroke(new BasicStroke(isSel ? 2.4f : 1.4f));
                g2.drawOval(ux + pad, uy + pad, size, size);
            }
            g2.setStroke(new BasicStroke(1f));

            // Short label
            String letter = tName.equals("Resource") ? "$" : tName.equals("Barracks") ? "K" : tName.substring(0, 1);
            g2.setColor(Color.WHITE);
            g2.setFont(new Font(Font.MONOSPACED, Font.BOLD, Math.max(9, grid / 2 - 1)));
            FontMetrics fm = g2.getFontMetrics();
            int lw = fm.stringWidth(letter);
            g2.drawString(letter, ux + grid / 2 - lw / 2, uy + grid / 2 + fm.getAscent() / 3);

            // Carried resources pip or resource amount
            if (u.getResources() > 0 && !tName.equals("Resource")) {
                g2.setColor(Color.decode("#34D399"));
                g2.fillOval(ux + grid - 7, uy + 2, 5, 5);
            } else if (tName.equals("Resource") && grid >= 18) {
                g2.setColor(Color.decode("#ECFDF5"));
                g2.setFont(new Font(Font.MONOSPACED, Font.PLAIN, Math.max(8, grid / 3)));
                g2.drawString(String.valueOf(u.getResources()), ux + 2, uy + grid - 2);
            }

            // HP bar
            if (!tName.equals("Resource") && u.getHitPoints() < u.getMaxHitPoints()) {
                int bw = Math.max(6, grid - 4);
                int bh = Math.max(2, grid / 7);
                g2.setColor(Color.decode("#7F1D1D"));
                g2.fillRect(ux + 2, uy + 1, bw, bh);
                g2.setColor(Color.decode("#22C55E"));
                int filled = Math.max(1, (int) Math.round(bw * ((double) u.getHitPoints() / Math.max(1, u.getMaxHitPoints()))));
                g2.fillRect(ux + 2, uy + 1, filled, bh);
            }

            // Building production progress + Queue count badge
            UnitActionAssignment uaa = state.getActionAssignment(u);
            if (uaa != null && uaa.action != null && uaa.action.getType() == UnitAction.TYPE_PRODUCE && !u.getType().canMove) {
                int etaTotal = Math.max(1, uaa.action.ETA(u));
                int etaRem = Math.max(0, uaa.time + etaTotal - state.getTime());
                float prog = Math.max(0f, Math.min(1f, 1f - ((float) etaRem / etaTotal)));
                g2.setColor(Color.decode("#38BDF8"));
                g2.fillRect(ux + 2, uy + grid - 4, Math.max(2, (int) ((grid - 4) * prog)), 3);
            }
            if (controller != null && u.getPlayer() == playerId && !u.getType().canMove) {
                int qSize = controller.getQueueSize(u.getID());
                if (qSize > 0) {
                    g2.setColor(Color.decode("#F59E0B"));
                    g2.fillRoundRect(ux + grid - 13, uy + 1, 12, 11, 4, 4);
                    g2.setColor(Color.BLACK);
                    g2.setFont(new Font(Font.MONOSPACED, Font.BOLD, 9));
                    g2.drawString("+" + qSize, ux + grid - 12, uy + 10);
                }
            }

            // Hold stance indicator
            if (controller != null && u.getPlayer() == playerId && u.getType().canMove) {
                HumanRTSController.UnitOrder ord = controller.getOrderSnapshot(u.getID());
                if (ord != null && ord.stance == HumanRTSController.Stance.HOLD) {
                    g2.setColor(Color.decode("#FDE047"));
                    g2.fillRect(ux + 2, uy + grid - 5, 4, 4);
                }
            }
        }

        // Build placement ghost preview or command mode cursor
        if (hoverCellX >= 0 && hoverCellY >= 0 && hoverCellX < mapW && hoverCellY < mapH) {
            int hx = startX + hoverCellX * grid;
            int hy = startY + hoverCellY * grid;
            if (commandMode == CommandMode.BUILD_BASE || commandMode == CommandMode.BUILD_BARRACKS) {
                boolean freeHere = pgs.getAllFree()[hoverCellX][hoverCellY];
                g2.setColor(freeHere ? new Color(34, 197, 94, 110) : new Color(245, 158, 11, 110));
                g2.fillRect(hx, hy, grid, grid);
                g2.setColor(freeHere ? Color.decode("#22C55E") : Color.decode("#F59E0B"));
                g2.setStroke(new BasicStroke(2f));
                g2.drawRect(hx + 1, hy + 1, grid - 2, grid - 2);
                String tag = commandMode == CommandMode.BUILD_BASE ? "BASE (10)" : "BARRACKS (5)";
                g2.setFont(new Font(Font.SANS_SERIF, Font.BOLD, 11));
                g2.drawString(tag, hx, Math.max(14, hy - 4));
            } else if (commandMode == CommandMode.ATTACK_MOVE) {
                g2.setColor(Color.decode("#FB923C"));
                g2.setStroke(new BasicStroke(2f));
                g2.drawOval(hx + 3, hy + 3, grid - 6, grid - 6);
            } else if (commandMode == CommandMode.PATROL) {
                g2.setColor(Color.decode("#A78BFA"));
                g2.setStroke(new BasicStroke(2f));
                g2.drawOval(hx + 3, hy + 3, grid - 6, grid - 6);
            }
        }

        // Active drag-box selection rectangle
        if (dragStartX >= 0 && dragCurrX >= 0) {
            int rx = Math.min(dragStartX, dragCurrX);
            int ry = Math.min(dragStartY, dragCurrY);
            int rw = Math.abs(dragCurrX - dragStartX);
            int rh = Math.abs(dragCurrY - dragStartY);
            g2.setColor(new Color(34, 197, 94, 45));
            g2.fillRect(rx, ry, rw, rh);
            g2.setColor(Color.decode("#4ADE80"));
            g2.setStroke(new BasicStroke(1.5f));
            g2.drawRect(rx, ry, rw, rh);
        }

        g2.dispose();
    }
}
