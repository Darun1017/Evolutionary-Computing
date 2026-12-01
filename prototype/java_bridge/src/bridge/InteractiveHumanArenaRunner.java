package bridge;

import ai.core.AI;
import ai.core.ParameterSpecification;
import ai.*;
import ai.abstraction.*;
import ai.abstraction.pathfinding.BFSPathFinding;
import com.eclipsesource.json.JsonArray;
import com.eclipsesource.json.JsonObject;
import gui.MouseController;
import gui.PhysicalGameStateMouseJFrame;

import java.awt.event.WindowAdapter;
import java.awt.event.WindowEvent;
import java.io.BufferedReader;
import java.io.InputStreamReader;
import java.util.*;
import java.util.concurrent.ConcurrentLinkedQueue;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;
import rts.*;
import rts.units.Unit;
import rts.units.UnitType;
import rts.units.UnitTypeTable;
import util.Pair;

/**
 * Interactive microRTS bridge supporting:
 * - "web": Browser-controlled Player 0 (via stdin commands) vs Bot/Evolved AI, streaming GameState JSON + behavior telemetry.
 * - "gui": Native Java Swing MouseController window for Player 0 vs Bot, streaming live GameState JSON + behavior telemetry.
 * - "watch": AI vs AI visual stream for browser replay/live canvas.
 */
public class InteractiveHumanArenaRunner {

    static class WebHumanAI extends AbstractionLayerAI {
        UnitTypeTable utt;
        UnitType workerType, baseType, barracksType, lightType, heavyType, rangedType;
        boolean autoHarvest = true;
        final Set<Long> manualTaskedUnits = new HashSet<>();
        final List<String> pendingCmdEvents = new ArrayList<>();

        public WebHumanAI(UnitTypeTable a_utt) {
            super(new BFSPathFinding());
            reset(a_utt);
        }

        @Override
        public void reset() {
            super.reset();
        }

        @Override
        public void reset(UnitTypeTable a_utt) {
            utt = a_utt;
            workerType = utt.getUnitType("Worker");
            baseType = utt.getUnitType("Base");
            barracksType = utt.getUnitType("Barracks");
            lightType = utt.getUnitType("Light");
            heavyType = utt.getUnitType("Heavy");
            rangedType = utt.getUnitType("Ranged");
        }

        @Override
        public AI clone() {
            return new WebHumanAI(utt);
        }

        @Override
        public List<ParameterSpecification> getParameters() {
            return new ArrayList<>();
        }

        public void handleCommand(String cmdLine, GameState gs, int player) {
            if (cmdLine == null || cmdLine.isEmpty()) return;
            String[] parts = cmdLine.trim().split("\\s+");
            if (parts.length == 0) return;
            String op = parts[0].toUpperCase();
            PhysicalGameState pgs = gs.getPhysicalGameState();
            Player p = gs.getPlayer(player);

            try {
                if (op.equals("AUTO_HARVEST") && parts.length >= 2) {
                    autoHarvest = parts[1].equals("1") || parts[1].equalsIgnoreCase("true");
                    pendingCmdEvents.add("Auto-harvest " + (autoHarvest ? "enabled" : "disabled"));
                } else if (op.equals("TRAIN") && parts.length >= 3) {
                    long uid = Long.parseLong(parts[1]);
                    String tName = parts[2];
                    Unit u = gs.getUnit(uid);
                    UnitType ut = utt.getUnitType(tName);
                    if (u != null && u.getPlayer() == player && ut != null) {
                        train(u, ut);
                    }
                } else if (op.equals("BUILD") && parts.length >= 5) {
                    long uid = Long.parseLong(parts[1]);
                    String tName = parts[2];
                    int tx = Integer.parseInt(parts[3]);
                    int ty = Integer.parseInt(parts[4]);
                    Unit u = gs.getUnit(uid);
                    UnitType ut = utt.getUnitType(tName);
                    if (u != null && u.getPlayer() == player && ut != null && u.getType().canMove) {
                        tx = Math.max(0, Math.min(pgs.getWidth() - 1, tx));
                        ty = Math.max(0, Math.min(pgs.getHeight() - 1, ty));
                        int pos = findBuildingPosition(new LinkedList<>(), tx, ty, p, pgs);
                        int bx = (pos >= 0) ? (pos % pgs.getWidth()) : tx;
                        int by = (pos >= 0) ? (pos / pgs.getWidth()) : ty;
                        manualTaskedUnits.add(uid);
                        build(u, ut, bx, by);
                    }
                } else if (op.equals("HARVEST") && parts.length >= 4) {
                    long uid = Long.parseLong(parts[1]);
                    long resId = Long.parseLong(parts[2]);
                    long baseId = Long.parseLong(parts[3]);
                    Unit u = gs.getUnit(uid);
                    if (u != null && u.getPlayer() == player && u.getType().canHarvest) {
                        Unit res = (resId >= 0) ? gs.getUnit(resId) : findNearestResource(u, pgs);
                        Unit base = (baseId >= 0) ? gs.getUnit(baseId) : findNearestBase(u, player, pgs);
                        if (res != null && base != null) {
                            manualTaskedUnits.remove(uid);
                            harvest(u, res, base);
                        }
                    }
                } else if (op.equals("MOVE") && parts.length >= 4) {
                    long uid = Long.parseLong(parts[1]);
                    int tx = Math.max(0, Math.min(pgs.getWidth() - 1, Integer.parseInt(parts[2])));
                    int ty = Math.max(0, Math.min(pgs.getHeight() - 1, Integer.parseInt(parts[3])));
                    Unit u = gs.getUnit(uid);
                    if (u != null && u.getPlayer() == player && u.getType().canMove) {
                        manualTaskedUnits.add(uid);
                        move(u, tx, ty);
                    }
                } else if (op.equals("ATTACK") && parts.length >= 3) {
                    long uid = Long.parseLong(parts[1]);
                    long targetId = Long.parseLong(parts[2]);
                    Unit u = gs.getUnit(uid);
                    Unit target = gs.getUnit(targetId);
                    if (u != null && u.getPlayer() == player && u.getType().canAttack && target != null) {
                        manualTaskedUnits.add(uid);
                        attack(u, target);
                    }
                } else if (op.equals("ATTACK_POS") && parts.length >= 4) {
                    long uid = Long.parseLong(parts[1]);
                    int tx = Integer.parseInt(parts[2]);
                    int ty = Integer.parseInt(parts[3]);
                    Unit u = gs.getUnit(uid);
                    if (u != null && u.getPlayer() == player && u.getType().canMove) {
                        manualTaskedUnits.add(uid);
                        Unit nearestEnemy = findClosestEnemyToPoint(tx, ty, player, pgs);
                        if (nearestEnemy != null) {
                            attack(u, nearestEnemy);
                        } else {
                            move(u, tx, ty);
                        }
                    }
                } else if (op.equals("ATTACK_ALL")) {
                    int sent = 0;
                    for (Unit u : pgs.getUnits()) {
                        if (u.getPlayer() == player && u.getType().canAttack && !u.getType().canHarvest) {
                            Unit enemy = findClosestEnemyToPoint(u.getX(), u.getY(), player, pgs);
                            if (enemy != null) {
                                manualTaskedUnits.add(u.getID());
                                attack(u, enemy);
                                sent++;
                            }
                        }
                    }
                    if (sent > 0) {
                        pendingCmdEvents.add("Ordered full army wave (" + sent + " combat units) to attack");
                    }
                } else if (op.equals("RETREAT_ALL")) {
                    Unit base = findNearestBase(null, player, pgs);
                    if (base != null) {
                        int moved = 0;
                        for (Unit u : pgs.getUnits()) {
                            if (u.getPlayer() == player && u.getType().canAttack && !u.getType().canHarvest) {
                                move(u, base.getX(), base.getY());
                                moved++;
                            }
                        }
                        if (moved > 0) {
                            pendingCmdEvents.add("Recalled " + moved + " combat units to base");
                        }
                    }
                }
            } catch (Exception ignored) {
            }
        }

        private Unit findNearestResource(Unit u, PhysicalGameState pgs) {
            Unit best = null;
            int bestD = Integer.MAX_VALUE;
            for (Unit u2 : pgs.getUnits()) {
                if (u2.getType().isResource) {
                    int d = Math.abs(u2.getX() - u.getX()) + Math.abs(u2.getY() - u.getY());
                    if (d < bestD) { bestD = d; best = u2; }
                }
            }
            return best;
        }

        private Unit findNearestBase(Unit u, int player, PhysicalGameState pgs) {
            Unit best = null;
            int bestD = Integer.MAX_VALUE;
            for (Unit u2 : pgs.getUnits()) {
                if (u2.getType().isStockpile && u2.getPlayer() == player) {
                    int d = (u == null) ? 0 : (Math.abs(u2.getX() - u.getX()) + Math.abs(u2.getY() - u.getY()));
                    if (d < bestD) { bestD = d; best = u2; }
                }
            }
            return best;
        }

        private Unit findClosestEnemyToPoint(int x, int y, int player, PhysicalGameState pgs) {
            Unit best = null;
            int bestD = Integer.MAX_VALUE;
            for (Unit u2 : pgs.getUnits()) {
                if (u2.getPlayer() >= 0 && u2.getPlayer() != player) {
                    int d = Math.abs(u2.getX() - x) + Math.abs(u2.getY() - y);
                    if (d < bestD) { bestD = d; best = u2; }
                }
            }
            return best;
        }

        @Override
        public PlayerAction getAction(int player, GameState gs) throws Exception {
            PhysicalGameState pgs = gs.getPhysicalGameState();
            if (autoHarvest) {
                for (Unit u : pgs.getUnits()) {
                    if (u.getPlayer() == player && u.getType().canHarvest) {
                        AbstractAction aa = getAbstractAction(u);
                        boolean inactive = (aa == null || aa instanceof Idle || aa.completed(gs));
                        if (inactive && gs.getActionAssignment(u) == null) {
                            manualTaskedUnits.remove(u.getID());
                            Unit res = findNearestResource(u, pgs);
                            Unit base = findNearestBase(u, player, pgs);
                            if (res != null && base != null) {
                                harvest(u, res, base);
                            }
                        }
                    }
                }
            }
            return translateActions(player, gs);
        }
    }

    static class BehaviorTracker {
        int workersBuilt = 0;
        int postBarracksWorkersBuilt = 0;
        int peakWorkers = 1;
        int barracksBuilt = 0;
        int firstBarracksCycle = -1;
        int resourcesAtFirstBarracks = 0;
        int secondBarracksCycle = -1;
        int basesBuilt = 0;
        int secondBaseCycle = -1;

        int lightBuilt = 0;
        int heavyBuilt = 0;
        int rangedBuilt = 0;
        int postBarracksMilitaryBuilt = 0;

        int firstAttackCycle = -1;
        int armyAtFirstAttack = 0;
        int totalAttackCommands = 0;
        int attacksOnEconomy = 0;
        int attacksOnMilitary = 0;

        int threatEpisodes = 0;
        int defensiveResponses = 0;
        int defenseDistSum = 0;
        int defenseDistCount = 0;
        int lastThreatCycle = -999;

        int rushThreatWorkersMax = 0;
        int rushCounterWorkersMax = 0;

        int earlyScoutMaxDist = 0;
        int attackWaveCount = 0;
        int attackWaveSizeSum = 0;
        int lastWaveCycle = -999;

        int multiTargetTicks = 0;
        int focusedMultiTargetTicks = 0;

        int workerOffenseCycles = 0;
        int workerHarvestCycles = 0;

        int techSwitchCount = 0;
        String lastMilTypeTrained = "";
        int peakResources = 5;

        int homeBaseX = 2;
        int homeBaseY = 2;
        boolean homeBaseSet = false;

        final List<String> recentEvents = new ArrayList<>();

        private void addEvent(int cycle, String msg) {
            recentEvents.add("[c" + cycle + "] " + msg);
            if (recentEvents.size() > 60) {
                recentEvents.remove(0);
            }
        }

        public void observeBeforeIssue(GameState gs, PlayerAction pa0, int player) {
            PhysicalGameState pgs = gs.getPhysicalGameState();
            int cycle = gs.getTime();
            Player p0 = gs.getPlayer(player);
            if (p0.getResources() > peakResources) peakResources = p0.getResources();

            int nWorkers = 0, nArmy = 0, nBases = 0;
            Unit myBase = null;
            for (Unit u : pgs.getUnits()) {
                if (u.getPlayer() == player) {
                    String t = u.getType().name;
                    if (t.equals("Worker")) nWorkers++;
                    else if (t.equals("Base")) {
                        nBases++;
                        if (myBase == null) myBase = u;
                    } else if (!t.equals("Barracks") && u.getType().canAttack) {
                        nArmy++;
                    }
                }
            }
            if (myBase != null && !homeBaseSet) {
                homeBaseX = myBase.getX();
                homeBaseY = myBase.getY();
                homeBaseSet = true;
            }
            if (nWorkers > peakWorkers) peakWorkers = nWorkers;

            int bx = (myBase != null) ? myBase.getX() : homeBaseX;
            int by = (myBase != null) ? myBase.getY() : homeBaseY;

            // Threat detection near base
            int enemiesNearBase = 0;
            for (Unit u : pgs.getUnits()) {
                if (u.getPlayer() >= 0 && u.getPlayer() != player && u.getType().canAttack) {
                    int d = Math.abs(u.getX() - bx) + Math.abs(u.getY() - by);
                    if (d <= Math.max(5, pgs.getWidth() / 2)) {
                        enemiesNearBase++;
                    }
                }
            }
            if (enemiesNearBase >= 1 && (cycle - lastThreatCycle) >= 25) {
                threatEpisodes++;
                lastThreatCycle = cycle;
                if (cycle <= 350 && nWorkers > rushThreatWorkersMax) {
                    rushThreatWorkersMax = nWorkers;
                }
            }

            // Early scout tracking (cycle < 180)
            if (cycle < 180) {
                for (Unit u : pgs.getUnits()) {
                    if (u.getPlayer() == player && u.getType().canHarvest) {
                        int d = Math.abs(u.getX() - bx) + Math.abs(u.getY() - by);
                        if (d > earlyScoutMaxDist) earlyScoutMaxDist = d;
                    }
                }
            }

            // Inspect issued actions for Player 0
            int attackingThisTick = 0;
            int workerDefendingThisTick = 0;
            boolean respondedDefensivelyThisTick = false;
            Set<String> attackTargetsThisTick = new HashSet<>();

            for (Pair<Unit, UnitAction> pair : pa0.getActions()) {
                Unit u = pair.m_a;
                UnitAction ua = pair.m_b;
                int utype = ua.getType();
                String unitName = u.getType().name;

                if (utype == UnitAction.TYPE_PRODUCE && ua.getUnitType() != null) {
                    String prod = ua.getUnitType().name;
                    if (prod.equals("Worker")) {
                        workersBuilt++;
                        if (barracksBuilt > 0) postBarracksWorkersBuilt++;
                        addEvent(cycle, "Trained Worker (total trained: " + workersBuilt + ")");
                    } else if (prod.equals("Barracks")) {
                        barracksBuilt++;
                        if (firstBarracksCycle < 0) {
                            firstBarracksCycle = cycle;
                            resourcesAtFirstBarracks = p0.getResources();
                            addEvent(cycle, "Built 1st Barracks (res=" + p0.getResources() + ")");
                        } else if (secondBarracksCycle < 0) {
                            secondBarracksCycle = cycle;
                            addEvent(cycle, "Built 2nd Barracks");
                        }
                    } else if (prod.equals("Base")) {
                        basesBuilt++;
                        if (secondBaseCycle < 0) {
                            secondBaseCycle = cycle;
                            addEvent(cycle, "Expanded: 2nd Base built");
                        }
                    } else if (prod.equals("Light") || prod.equals("Heavy") || prod.equals("Ranged")) {
                        if (prod.equals("Light")) lightBuilt++;
                        else if (prod.equals("Heavy")) heavyBuilt++;
                        else rangedBuilt++;
                        if (barracksBuilt > 0) postBarracksMilitaryBuilt++;
                        if (!lastMilTypeTrained.isEmpty() && !lastMilTypeTrained.equals(prod)) {
                            techSwitchCount++;
                        }
                        lastMilTypeTrained = prod;
                        addEvent(cycle, "Trained " + prod + " (L:" + lightBuilt + " H:" + heavyBuilt + " R:" + rangedBuilt + ")");
                    }
                } else if (utype == UnitAction.TYPE_HARVEST || utype == UnitAction.TYPE_RETURN) {
                    if (unitName.equals("Worker")) workerHarvestCycles++;
                } else if (utype == UnitAction.TYPE_ATTACK_LOCATION) {
                    totalAttackCommands++;
                    attackingThisTick++;
                    int ax = ua.getLocationX();
                    int ay = ua.getLocationY();
                    attackTargetsThisTick.add(ax + "," + ay);

                    Unit target = pgs.getUnitAt(ax, ay);
                    if (target != null && target.getPlayer() >= 0 && target.getPlayer() != player) {
                        if (target.getType().canHarvest || target.getType().isStockpile) {
                            attacksOnEconomy++;
                        } else {
                            attacksOnMilitary++;
                        }
                    }

                    int distFromOwnBase = Math.abs(u.getX() - bx) + Math.abs(u.getY() - by);
                    if (enemiesNearBase > 0 && distFromOwnBase <= Math.max(5, pgs.getWidth() / 2)) {
                        respondedDefensivelyThisTick = true;
                        defenseDistSum += distFromOwnBase;
                        defenseDistCount++;
                        if (unitName.equals("Worker")) workerDefendingThisTick++;
                    } else if (firstAttackCycle < 0) {
                        firstAttackCycle = cycle;
                        armyAtFirstAttack = Math.max(1, nArmy + (unitName.equals("Worker") ? 1 : 0));
                        addEvent(cycle, "First offensive attack (army=" + armyAtFirstAttack + ")");
                    }
                    if (unitName.equals("Worker") && distFromOwnBase > Math.max(4, pgs.getWidth() / 3)) {
                        workerOffenseCycles++;
                    }
                } else if (utype == UnitAction.TYPE_MOVE) {
                    int dir = ua.getDirection();
                    int nx = u.getX() + (dir >= 0 && dir < 4 ? UnitAction.DIRECTION_OFFSET_X[dir] : 0);
                    int ny = u.getY() + (dir >= 0 && dir < 4 ? UnitAction.DIRECTION_OFFSET_Y[dir] : 0);
                    int distNew = Math.abs(nx - bx) + Math.abs(ny - by);
                    int distOld = Math.abs(u.getX() - bx) + Math.abs(u.getY() - by);
                    if (unitName.equals("Worker") && distNew > pgs.getWidth() / 2 && distNew > distOld) {
                        workerOffenseCycles++;
                    }
                    if (!unitName.equals("Worker") && distNew > pgs.getWidth() / 2 && firstAttackCycle < 0) {
                        firstAttackCycle = cycle;
                        armyAtFirstAttack = Math.max(1, nArmy);
                        addEvent(cycle, "First offensive push (army=" + armyAtFirstAttack + ")");
                    }
                }
            }

            if (respondedDefensivelyThisTick) {
                defensiveResponses++;
            }
            if (cycle <= 350 && workerDefendingThisTick > rushCounterWorkersMax) {
                rushCounterWorkersMax = workerDefendingThisTick;
            }
            if (attackingThisTick > 0 && (cycle - lastWaveCycle) >= 20) {
                attackWaveCount++;
                attackWaveSizeSum += Math.max(attackingThisTick, nArmy > 0 ? nArmy : attackingThisTick);
                lastWaveCycle = cycle;
            }
            if (attackingThisTick >= 2) {
                multiTargetTicks++;
                if (attackTargetsThisTick.size() == 1) {
                    focusedMultiTargetTicks++;
                }
            }
        }

        public JsonObject toJson(GameState gs) {
            JsonObject obj = new JsonObject();
            obj.add("workers_built", workersBuilt);
            obj.add("post_barracks_workers_built", postBarracksWorkersBuilt);
            obj.add("peak_workers", peakWorkers);
            obj.add("barracks_built", barracksBuilt);
            obj.add("first_barracks_cycle", firstBarracksCycle);
            obj.add("resources_at_first_barracks", resourcesAtFirstBarracks);
            obj.add("second_barracks_cycle", secondBarracksCycle);
            obj.add("bases_built", basesBuilt);
            obj.add("second_base_cycle", secondBaseCycle);
            obj.add("light_built", lightBuilt);
            obj.add("heavy_built", heavyBuilt);
            obj.add("ranged_built", rangedBuilt);
            obj.add("post_barracks_military_built", postBarracksMilitaryBuilt);
            obj.add("first_attack_cycle", firstAttackCycle);
            obj.add("army_at_first_attack", armyAtFirstAttack);
            obj.add("total_attack_commands", totalAttackCommands);
            obj.add("attacks_on_economy", attacksOnEconomy);
            obj.add("attacks_on_military", attacksOnMilitary);
            obj.add("threat_episodes", threatEpisodes);
            obj.add("defensive_responses", defensiveResponses);
            obj.add("defense_dist_avg", defenseDistCount > 0 ? (double) defenseDistSum / defenseDistCount : -1.0);
            obj.add("rush_threat_workers_max", rushThreatWorkersMax);
            obj.add("rush_counter_workers_max", rushCounterWorkersMax);
            obj.add("early_scout_max_dist", earlyScoutMaxDist);
            obj.add("attack_wave_count", attackWaveCount);
            obj.add("attack_wave_avg_size", attackWaveCount > 0 ? (double) attackWaveSizeSum / attackWaveCount : 1.0);
            obj.add("multi_target_ticks", multiTargetTicks);
            obj.add("focused_multi_target_ticks", focusedMultiTargetTicks);
            obj.add("worker_offense_cycles", workerOffenseCycles);
            obj.add("worker_harvest_cycles", workerHarvestCycles);
            obj.add("tech_switch_count", techSwitchCount);
            obj.add("peak_resources", peakResources);
            obj.add("map_width", gs.getPhysicalGameState().getWidth());
            obj.add("map_height", gs.getPhysicalGameState().getHeight());
            obj.add("cycles_played", gs.getTime());

            JsonArray ev = new JsonArray();
            for (String s : recentEvents) ev.add(s);
            obj.add("events", ev);
            return obj;
        }
    }

    private static String serializeState(GameState gs, BehaviorTracker tracker, boolean paused, int periodMs, boolean autoHarvest, String eventBanner) {
        PhysicalGameState pgs = gs.getPhysicalGameState();
        int w = pgs.getWidth(), h = pgs.getHeight();
        StringBuilder terrain = new StringBuilder(w * h);
        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++) {
                terrain.append(pgs.getTerrain(x, y));
            }
        }
        JsonObject root = new JsonObject();
        root.add("time", gs.getTime());
        root.add("width", w);
        root.add("height", h);
        root.add("terrain", terrain.toString());
        root.add("p0_resources", gs.getPlayer(0).getResources());
        root.add("p1_resources", gs.getPlayer(1).getResources());
        root.add("paused", paused);
        root.add("period_ms", periodMs);
        root.add("auto_harvest", autoHarvest);
        if (eventBanner != null && !eventBanner.isEmpty()) {
            root.add("banner", eventBanner);
        }

        JsonArray unitsArr = new JsonArray();
        for (Unit u : pgs.getUnits()) {
            JsonObject uo = new JsonObject();
            uo.add("id", u.getID());
            uo.add("type", u.getType().name);
            uo.add("player", u.getPlayer());
            uo.add("x", u.getX());
            uo.add("y", u.getY());
            uo.add("hp", u.getHitPoints());
            uo.add("max_hp", u.getMaxHitPoints());
            uo.add("res", u.getResources());
            UnitActionAssignment uaa = gs.getActionAssignment(u);
            if (uaa != null && uaa.action != null) {
                uo.add("action", uaa.action.getActionName());
                if (uaa.action.getUnitType() != null) {
                    uo.add("producing", uaa.action.getUnitType().name);
                }
            } else {
                uo.add("action", "idle");
            }
            unitsArr.add(uo);
        }
        root.add("units", unitsArr);
        if (tracker != null) {
            root.add("telemetry", tracker.toJson(gs));
        }
        return root.toString();
    }

    public static void main(String[] args) throws Exception {
        String mode = args.length > 0 ? args[0].toLowerCase() : "web";
        String ai1Spec = args.length > 1 ? args[1] : "HUMAN";
        String ai2Spec = args.length > 2 ? args[2] : "LightRush";
        String mapPath = args.length > 3 ? args[3] : "maps/8x8/basesWorkers8x8.xml";
        int maxCycles = args.length > 4 ? Integer.parseInt(args[4]) : 4500;
        final AtomicInteger periodMs = new AtomicInteger(args.length > 5 ? Integer.parseInt(args[5]) : (mode.equals("watch") ? 35 : 90));

        UnitTypeTable utt = new UnitTypeTable();
        PhysicalGameState pgs = PhysicalGameState.load(mapPath, utt);
        GameState gs = new GameState(pgs, utt);

        final ConcurrentLinkedQueue<String> cmdQueue = new ConcurrentLinkedQueue<>();
        final AtomicBoolean stopRequested = new AtomicBoolean(false);
        final AtomicBoolean paused = new AtomicBoolean(false);

        Thread stdinThread = new Thread(() -> {
            try (BufferedReader br = new BufferedReader(new InputStreamReader(System.in))) {
                String line;
                while ((line = br.readLine()) != null) {
                    line = line.trim();
                    if (line.isEmpty()) continue;
                    String upper = line.toUpperCase();
                    if (upper.equals("FINISH") || upper.equals("EXIT") || upper.equals("RESIGN")) {
                        stopRequested.set(true);
                        break;
                    } else if (upper.startsWith("PAUSE")) {
                        String[] p = upper.split("\\s+");
                        paused.set(p.length > 1 ? p[1].equals("1") : !paused.get());
                    } else if (upper.startsWith("SPEED")) {
                        String[] p = upper.split("\\s+");
                        if (p.length > 1) {
                            int ms = Math.max(15, Math.min(500, Integer.parseInt(p[1])));
                            periodMs.set(ms);
                        }
                    } else {
                        cmdQueue.add(line);
                    }
                }
            } catch (Exception ignored) {
            }
        });
        stdinThread.setDaemon(true);
        stdinThread.start();

        PhysicalGameStateMouseJFrame guiFrame = null;
        AI ai1;
        WebHumanAI webHumanAI = null;
        if (mode.equals("gui")) {
            PhysicalGameStatePanelWrap panelWrap = new PhysicalGameStatePanelWrap(gs);
            guiFrame = new PhysicalGameStateMouseJFrame("TD-CCEA Evaluator Arena — You (Blue) vs " + ai2Spec + " (Red)", 680, 680, panelWrap.panel);
            guiFrame.addWindowListener(new WindowAdapter() {
                @Override
                public void windowClosing(WindowEvent e) {
                    stopRequested.set(true);
                }
            });
            ai1 = new MouseController(guiFrame);
        } else if (ai1Spec.equalsIgnoreCase("HUMAN")) {
            webHumanAI = new WebHumanAI(utt);
            ai1 = webHumanAI;
        } else {
            ai1 = DualEvolvedVisualRunner.createAI(ai1Spec, utt);
        }

        AI ai2 = DualEvolvedVisualRunner.createAI(ai2Spec, utt);
        BehaviorTracker tracker = new BehaviorTracker();

        System.out.println("READY");
        System.out.println("STATE:" + serializeState(gs, tracker, paused.get(), periodMs.get(),
                webHumanAI == null || webHumanAI.autoHarvest, null));
        System.out.flush();

        boolean gameover = false;
        long nextUpdate = System.currentTimeMillis() + periodMs.get();
        int lastEmitCycle = -1;

        while (!gameover && gs.getTime() < maxCycles && !stopRequested.get()) {
            // Process pending human commands promptly
            boolean processedCmd = false;
            while (!cmdQueue.isEmpty()) {
                String cmd = cmdQueue.poll();
                if (webHumanAI != null && cmd != null) {
                    webHumanAI.handleCommand(cmd, gs, 0);
                    processedCmd = true;
                }
            }

            if (paused.get()) {
                if (processedCmd) {
                    System.out.println("STATE:" + serializeState(gs, tracker, true, periodMs.get(),
                            webHumanAI == null || webHumanAI.autoHarvest, null));
                    System.out.flush();
                }
                Thread.sleep(15);
                nextUpdate = System.currentTimeMillis() + periodMs.get();
                continue;
            }

            long now = System.currentTimeMillis();
            if (now >= nextUpdate) {
                PlayerAction pa1 = ai1.getAction(0, gs);
                PlayerAction pa2 = ai2.getAction(1, gs);
                tracker.observeBeforeIssue(gs, pa1, 0);
                if (webHumanAI != null && !webHumanAI.pendingCmdEvents.isEmpty()) {
                    for (String ev : webHumanAI.pendingCmdEvents) {
                        tracker.addEvent(gs.getTime(), ev);
                    }
                    webHumanAI.pendingCmdEvents.clear();
                }
                gs.issueSafe(pa1);
                gs.issueSafe(pa2);
                gameover = gs.cycle();
                if (guiFrame != null) {
                    guiFrame.repaint();
                }
                if (gs.getTime() - lastEmitCycle >= 2 || processedCmd || gameover) {
                    System.out.println("STATE:" + serializeState(gs, tracker, paused.get(), periodMs.get(),
                            webHumanAI == null || webHumanAI.autoHarvest, null));
                    System.out.flush();
                    lastEmitCycle = gs.getTime();
                }
                nextUpdate = now + periodMs.get();
            } else {
                Thread.sleep(4);
            }
        }

        int winner = gs.winner();
        ai1.gameOver(winner);
        ai2.gameOver(winner);

        JsonObject endObj = new JsonObject();
        endObj.add("winner", winner);
        endObj.add("cycles", gs.getTime());
        endObj.add("stopped_early", stopRequested.get());
        endObj.add("telemetry", tracker.toJson(gs));
        endObj.add("final_state", JsonObject.readFrom(serializeState(gs, tracker, paused.get(), periodMs.get(),
                webHumanAI == null || webHumanAI.autoHarvest, null)));
        System.out.println("MATCH_END:" + endObj.toString());
        System.out.flush();

        if (guiFrame != null) {
            Thread.sleep(1200);
            guiFrame.dispose();
        }
    }

    static class PhysicalGameStatePanelWrap {
        gui.PhysicalGameStatePanel panel;
        PhysicalGameStatePanelWrap(GameState gs) {
            this.panel = new gui.PhysicalGameStatePanel(gs);
        }
    }
}
