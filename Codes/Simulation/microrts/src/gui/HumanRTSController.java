package gui;

import ai.abstraction.*;
import ai.abstraction.pathfinding.BFSPathFinding;
import ai.core.AI;
import ai.core.ParameterSpecification;
import com.eclipsesource.json.JsonArray;
import com.eclipsesource.json.JsonObject;
import java.util.*;
import rts.*;
import rts.units.Unit;
import rts.units.UnitType;
import rts.units.UnitTypeTable;
import util.Pair;

/**
 * Full-featured human RTS controller for microRTS:
 * - Unit stances: IDLE, GUARD, MOVE, ATTACK_MOVE, ATTACK_TARGET, HOLD, PATROL, HARVEST, BUILD
 * - Per-building production queues (up to 5) and building Rally Points
 * - Smart build with snap via findBuildingPosition + auto-harvest after build completion
 * - Nearest-base Manhattan distance fix: Math.abs(dx) + Math.abs(dy)
 * - Telemetry logger normalizing human gameplay into the exact 20D vector for EvolvedBrainAI / SEM7_ERv2.py
 */
public class HumanRTSController extends AbstractionLayerAI {

    public enum Stance {
        IDLE, GUARD, MOVE, ATTACK_MOVE, ATTACK_TARGET, HOLD, PATROL, HARVEST, BUILD
    }

    public static class UnitOrder {
        public Stance stance = Stance.IDLE;
        public int tx = 0;
        public int ty = 0;
        public int originX = 0;
        public int originY = 0;
        public boolean patrolForward = true;
        public long targetUnitId = -1;
        public UnitType buildType = null;
        public int buildX = -1;
        public int buildY = -1;
        public long resourceId = -1;
        public long baseId = -1;
    }

    public static class RallyPoint {
        public int x;
        public int y;
        public long targetUnitId; // e.g., resource unit ID if rallied to mine

        public RallyPoint(int x, int y, long targetUnitId) {
            this.x = x;
            this.y = y;
            this.targetUnitId = targetUnitId;
        }
    }

    public static final int MAX_QUEUE_SIZE = 5;

    public static final String[] WEIGHT_NAMES = {
        "worker_ratio", "max_workers", "expand_threshold", "light_preference",
        "heavy_preference", "ranged_preference", "barracks_timing", "aggression",
        "attack_threshold", "defend_radius", "target_priority", "defense_trigger",
        "counter_rush", "tech_switch", "economy_pressure", "scout_priority",
        "group_attack", "second_barracks", "worker_fight_ratio", "focus_fire"
    };

    private final Map<Long, UnitOrder> orders = new LinkedHashMap<>();
    private final Map<Long, List<UnitType>> prodQueues = new LinkedHashMap<>();
    private final Map<Long, RallyPoint> rallyPoints = new LinkedHashMap<>();
    private final Set<Long> knownFriendlyIds = new HashSet<>();

    private String toastMessage = "";
    private long toastExpiryMs = 0L;

    // Telemetry metrics
    public int workersBuilt = 0;
    public int postBarracksWorkersBuilt = 0;
    public int peakWorkers = 1;
    public int barracksBuilt = 0;
    public int firstBarracksCycle = -1;
    public int resourcesAtFirstBarracks = 0;
    public int secondBarracksCycle = -1;
    public int basesBuilt = 0;
    public int secondBaseCycle = -1;

    public int lightBuilt = 0;
    public int heavyBuilt = 0;
    public int rangedBuilt = 0;
    public int postBarracksMilitaryBuilt = 0;

    public int firstAttackCycle = -1;
    public int armyAtFirstAttack = 0;
    public int totalAttackCommands = 0;
    public int attacksOnEconomy = 0;
    public int attacksOnMilitary = 0;

    public int threatEpisodes = 0;
    public int defensiveResponses = 0;
    public int defenseDistSum = 0;
    public int defenseDistCount = 0;
    private int lastThreatCycle = -999;

    public int rushThreatWorkersMax = 0;
    public int rushCounterWorkersMax = 0;
    public int earlyScoutMaxDist = 0;

    public int attackWaveCount = 0;
    public int attackWaveSizeSum = 0;
    private int lastWaveCycle = -999;

    public int multiTargetTicks = 0;
    public int focusedMultiTargetTicks = 0;
    public int workerOffenseCycles = 0;
    public int workerHarvestCycles = 0;

    public int techSwitchCount = 0;
    private String lastMilTypeTrained = "";
    public int peakResources = 5;
    private long resourceSampleSum = 0;
    private int resourceSampleCount = 0;
    private double retreatHpRatioSum = 0.0;
    private int retreatCount = 0;

    private int homeBaseX = 2;
    private int homeBaseY = 2;
    private boolean homeBaseSet = false;
    private final List<String> recentEvents = new ArrayList<>();

    public HumanRTSController() {
        super(new BFSPathFinding());
    }

    @Override
    public AI clone() {
        return new HumanRTSController();
    }

    @Override
    public List<ParameterSpecification> getParameters() {
        return new ArrayList<>();
    }

    @Override
    public synchronized void reset() {
        super.reset();
        orders.clear();
        prodQueues.clear();
        rallyPoints.clear();
        knownFriendlyIds.clear();
        toastMessage = "";
        toastExpiryMs = 0L;

        workersBuilt = 0;
        postBarracksWorkersBuilt = 0;
        peakWorkers = 1;
        barracksBuilt = 0;
        firstBarracksCycle = -1;
        resourcesAtFirstBarracks = 0;
        secondBarracksCycle = -1;
        basesBuilt = 0;
        secondBaseCycle = -1;
        lightBuilt = 0;
        heavyBuilt = 0;
        rangedBuilt = 0;
        postBarracksMilitaryBuilt = 0;
        firstAttackCycle = -1;
        armyAtFirstAttack = 0;
        totalAttackCommands = 0;
        attacksOnEconomy = 0;
        attacksOnMilitary = 0;
        threatEpisodes = 0;
        defensiveResponses = 0;
        defenseDistSum = 0;
        defenseDistCount = 0;
        lastThreatCycle = -999;
        rushThreatWorkersMax = 0;
        rushCounterWorkersMax = 0;
        earlyScoutMaxDist = 0;
        attackWaveCount = 0;
        attackWaveSizeSum = 0;
        lastWaveCycle = -999;
        multiTargetTicks = 0;
        focusedMultiTargetTicks = 0;
        workerOffenseCycles = 0;
        workerHarvestCycles = 0;
        techSwitchCount = 0;
        lastMilTypeTrained = "";
        peakResources = 5;
        resourceSampleSum = 0;
        resourceSampleCount = 0;
        retreatHpRatioSum = 0.0;
        retreatCount = 0;
        homeBaseSet = false;
        recentEvents.clear();
    }

    public synchronized void setToast(String msg) {
        this.toastMessage = msg;
        this.toastExpiryMs = System.currentTimeMillis() + 3200L;
    }

    public synchronized String getToast() {
        if (toastMessage == null || toastMessage.isEmpty()) return "";
        if (System.currentTimeMillis() > toastExpiryMs) {
            toastMessage = "";
            return "";
        }
        return toastMessage;
    }

    private void addEvent(int cycle, String msg) {
        recentEvents.add("[c" + cycle + "] " + msg);
        if (recentEvents.size() > 80) recentEvents.remove(0);
    }

    public synchronized List<UnitType> getQueueSnapshot(long buildingId) {
        List<UnitType> q = prodQueues.get(buildingId);
        return q == null ? Collections.emptyList() : new ArrayList<>(q);
    }

    public synchronized int getQueueSize(long buildingId) {
        List<UnitType> q = prodQueues.get(buildingId);
        return q == null ? 0 : q.size();
    }

    public synchronized RallyPoint getRallyPoint(long buildingId) {
        return rallyPoints.get(buildingId);
    }

    public synchronized UnitOrder getOrderSnapshot(long unitId) {
        UnitOrder o = orders.get(unitId);
        if (o == null) return null;
        UnitOrder copy = new UnitOrder();
        copy.stance = o.stance;
        copy.tx = o.tx;
        copy.ty = o.ty;
        copy.originX = o.originX;
        copy.originY = o.originY;
        copy.patrolForward = o.patrolForward;
        copy.targetUnitId = o.targetUnitId;
        copy.buildType = o.buildType;
        copy.buildX = o.buildX;
        copy.buildY = o.buildY;
        copy.resourceId = o.resourceId;
        copy.baseId = o.baseId;
        return copy;
    }

    // ────────────────────────────────────────────────────────────────
    //  Human Order Commands (thread-safe for Swing EDT & Paused play)
    // ────────────────────────────────────────────────────────────────

    public synchronized void queueTrain(Unit building, UnitType ut, GameState gs) {
        if (building == null || ut == null || gs == null) return;
        if (!building.getType().produces.contains(ut)) return;

        List<UnitType> q = prodQueues.computeIfAbsent(building.getID(), k -> new LinkedList<>());
        if (q.size() >= MAX_QUEUE_SIZE) {
            setToast(building.getType().name + " queue full (max " + MAX_QUEUE_SIZE + ")");
            return;
        }
        q.add(ut);
        Player p = gs.getPlayer(building.getPlayer());
        if (p != null && p.getResources() < ut.cost) {
            setToast("Queued " + ut.name + " (waiting for " + ut.cost + " resources, have " + p.getResources() + ")");
        } else {
            setToast("Queued " + ut.name + " (" + q.size() + "/" + MAX_QUEUE_SIZE + ")");
        }
    }

    public synchronized void cancelQueueAt(long buildingId, int index) {
        List<UnitType> q = prodQueues.get(buildingId);
        if (q != null && index >= 0 && index < q.size()) {
            UnitType removed = q.remove(index);
            setToast("Cancelled queued " + removed.name);
        }
    }

    public synchronized void setBuildingRally(Unit building, int x, int y, Unit targetUnit) {
        if (building == null) return;
        long tid = (targetUnit != null && targetUnit.getType().isResource) ? targetUnit.getID() : -1L;
        rallyPoints.put(building.getID(), new RallyPoint(x, y, tid));
        if (tid >= 0) {
            setToast(building.getType().name + " rally set to Resource at (" + x + "," + y + ")");
        } else {
            setToast(building.getType().name + " rally set to (" + x + "," + y + ")");
        }
    }

    public synchronized void issueMove(Unit u, int x, int y, GameState gs) {
        if (u == null || !u.getType().canMove) return;
        // Track defensive retreat if damaged combat unit moves toward base while enemy is close
        if (gs != null && u.getType().canAttack && !u.getType().canHarvest && u.getHitPoints() < u.getMaxHitPoints()) {
            Unit base = findNearestBase(u, u.getPlayer(), gs.getPhysicalGameState());
            if (base != null) {
                int dDest = Math.abs(x - base.getX()) + Math.abs(y - base.getY());
                int dCurr = Math.abs(u.getX() - base.getX()) + Math.abs(u.getY() - base.getY());
                if (dDest < dCurr) {
                    retreatHpRatioSum += (double) u.getHitPoints() / Math.max(1, u.getMaxHitPoints());
                    retreatCount++;
                }
            }
        }
        UnitOrder o = new UnitOrder();
        o.stance = Stance.MOVE;
        o.tx = x;
        o.ty = y;
        orders.put(u.getID(), o);
        move(u, x, y);
    }

    public synchronized void issueAttackMove(Unit u, int x, int y) {
        if (u == null || !u.getType().canMove) return;
        UnitOrder o = new UnitOrder();
        o.stance = Stance.ATTACK_MOVE;
        o.tx = x;
        o.ty = y;
        orders.put(u.getID(), o);
    }

    public synchronized void issueAttackTarget(Unit u, Unit target) {
        if (u == null || target == null || !u.getType().canAttack) return;
        UnitOrder o = new UnitOrder();
        o.stance = Stance.ATTACK_TARGET;
        o.targetUnitId = target.getID();
        o.tx = target.getX();
        o.ty = target.getY();
        orders.put(u.getID(), o);
        attack(u, target);
    }

    public synchronized void issueHold(Unit u) {
        if (u == null || !u.getType().canMove) return;
        UnitOrder o = new UnitOrder();
        o.stance = Stance.HOLD;
        o.tx = u.getX();
        o.ty = u.getY();
        orders.put(u.getID(), o);
        idle(u);
    }

    public synchronized void issueStop(Unit u) {
        if (u == null) return;
        if (u.getType().canMove) {
            UnitOrder o = new UnitOrder();
            o.stance = Stance.IDLE;
            orders.put(u.getID(), o);
            idle(u);
        } else {
            List<UnitType> q = prodQueues.get(u.getID());
            if (q != null) q.clear();
        }
    }

    public synchronized void issuePatrol(Unit u, int x, int y) {
        if (u == null || !u.getType().canMove) return;
        UnitOrder o = new UnitOrder();
        o.stance = Stance.PATROL;
        o.originX = u.getX();
        o.originY = u.getY();
        o.tx = x;
        o.ty = y;
        o.patrolForward = true;
        orders.put(u.getID(), o);
    }

    public synchronized void issueHarvest(Unit u, Unit resource, GameState gs) {
        if (u == null || !u.getType().canHarvest || gs == null) return;
        PhysicalGameState pgs = gs.getPhysicalGameState();
        Unit res = (resource != null && resource.getType().isResource) ? resource : findNearestResource(u, pgs);
        Unit base = findNearestBase(u, u.getPlayer(), pgs);
        if (res == null || base == null) {
            setToast("No reachable Resource or Base found for harvest");
            return;
        }
        UnitOrder o = new UnitOrder();
        o.stance = Stance.HARVEST;
        o.resourceId = res.getID();
        o.baseId = base.getID();
        orders.put(u.getID(), o);
        harvest(u, res, base);
    }

    public synchronized boolean issueSmartBuild(Unit worker, UnitType buildType, int desiredX, int desiredY, GameState gs) {
        if (worker == null || buildType == null || gs == null || !worker.getType().canMove) return false;
        PhysicalGameState pgs = gs.getPhysicalGameState();
        Player p = gs.getPlayer(worker.getPlayer());
        if (p != null && p.getResources() < buildType.cost) {
            setToast("Insufficient resources: " + buildType.name + " costs " + buildType.cost + " (have " + p.getResources() + ")");
            return false;
        }

        int bx = Math.max(0, Math.min(pgs.getWidth() - 1, desiredX));
        int by = Math.max(0, Math.min(pgs.getHeight() - 1, desiredY));
        boolean[][] free = pgs.getAllFree();
        if (!free[bx][by]) {
            int pos = findBuildingPosition(new LinkedList<>(), bx, by, p, pgs);
            if (pos < 0) {
                setToast("No valid build site near (" + bx + "," + by + ")");
                return false;
            }
            bx = pos % pgs.getWidth();
            by = pos / pgs.getWidth();
        }

        UnitOrder o = new UnitOrder();
        o.stance = Stance.BUILD;
        o.buildType = buildType;
        o.buildX = bx;
        o.buildY = by;
        orders.put(worker.getID(), o);
        build(worker, buildType, bx, by);
        setToast("Worker building " + buildType.name + " at (" + bx + "," + by + ")");
        return true;
    }

    // ────────────────────────────────────────────────────────────────
    //  Main Cycle Loop
    // ────────────────────────────────────────────────────────────────

    @Override
    public synchronized PlayerAction getAction(int player, GameState gs) throws Exception {
        PhysicalGameState pgs = gs.getPhysicalGameState();
        Player p = gs.getPlayer(player);

        // Clean up orders/queues for dead units
        Set<Long> aliveIds = new HashSet<>();
        for (Unit u : pgs.getUnits()) {
            aliveIds.add(u.getID());
        }
        orders.keySet().retainAll(aliveIds);
        prodQueues.keySet().retainAll(aliveIds);
        rallyPoints.keySet().retainAll(aliveIds);

        // First-cycle initialization of known units
        if (knownFriendlyIds.isEmpty()) {
            for (Unit u : pgs.getUnits()) {
                if (u.getPlayer() == player) {
                    knownFriendlyIds.add(u.getID());
                    if (u.getType().name.equals("Base") && !homeBaseSet) {
                        homeBaseX = u.getX();
                        homeBaseY = u.getY();
                        homeBaseSet = true;
                    }
                    if (u.getType().canAttack && !u.getType().canHarvest) {
                        UnitOrder o = new UnitOrder();
                        o.stance = Stance.GUARD;
                        orders.put(u.getID(), o);
                    }
                }
            }
        } else {
            // Check newly spawned friendly units -> apply rally points or default stance
            for (Unit u : pgs.getUnits()) {
                if (u.getPlayer() == player && !knownFriendlyIds.contains(u.getID())) {
                    knownFriendlyIds.add(u.getID());
                    applySpawnRallyOrDefault(u, player, gs, pgs);
                }
            }
        }

        // 1. Dispatch per-building production queues cleanly
        int reservedRes = 0;
        for (Unit u : pgs.getUnits()) {
            if (u.getPlayer() == player && !u.getType().canMove) {
                List<UnitType> q = prodQueues.get(u.getID());
                if (q != null && !q.isEmpty() && gs.getActionAssignment(u) == null) {
                    UnitType nextType = q.get(0);
                    if (p.getResources() - reservedRes >= nextType.cost && hasFreeAdjacent(u, gs, pgs)) {
                        q.remove(0);
                        reservedRes += nextType.cost;
                        train(u, nextType);
                    }
                }
            }
        }

        // 2. Maintain unit orders & tactical stances
        for (Unit u : pgs.getUnits()) {
            if (u.getPlayer() != player || !u.getType().canMove) continue;
            UnitOrder o = orders.get(u.getID());
            if (o == null) {
                o = new UnitOrder();
                o.stance = u.getType().canAttack && !u.getType().canHarvest ? Stance.GUARD : Stance.IDLE;
                orders.put(u.getID(), o);
            }

            switch (o.stance) {
                case BUILD: {
                    Unit builtHere = pgs.getUnitAt(o.buildX, o.buildY);
                    if (builtHere != null) {
                        // Building completed -> auto-send worker to harvest nearby resources
                        Unit res = findNearestResource(u, pgs);
                        Unit base = findNearestBase(u, player, pgs);
                        if (res != null && base != null) {
                            o.stance = Stance.HARVEST;
                            o.resourceId = res.getID();
                            o.baseId = base.getID();
                            harvest(u, res, base);
                        } else {
                            o.stance = Stance.IDLE;
                            idle(u);
                        }
                    } else {
                        AbstractAction aa = getAbstractAction(u);
                        if (!(aa instanceof Build)) {
                            build(u, o.buildType, o.buildX, o.buildY);
                        }
                    }
                    break;
                }
                case HARVEST: {
                    Unit res = gs.getUnit(o.resourceId);
                    Unit base = gs.getUnit(o.baseId);
                    if (res == null) res = findNearestResource(u, pgs);
                    if (base == null) base = findNearestBase(u, player, pgs);
                    if (res != null && base != null) {
                        o.resourceId = res.getID();
                        o.baseId = base.getID();
                        AbstractAction aa = getAbstractAction(u);
                        if (!(aa instanceof Harvest) || ((Harvest) aa).getTarget() != res || ((Harvest) aa).getBase() != base) {
                            harvest(u, res, base);
                        }
                    } else {
                        o.stance = Stance.IDLE;
                        idle(u);
                    }
                    break;
                }
                case MOVE: {
                    if (u.getX() == o.tx && u.getY() == o.ty) {
                        o.stance = (u.getType().canAttack && !u.getType().canHarvest) ? Stance.GUARD : Stance.IDLE;
                        idle(u);
                    } else {
                        AbstractAction aa = getAbstractAction(u);
                        if (!(aa instanceof Move)) {
                            move(u, o.tx, o.ty);
                        }
                    }
                    break;
                }
                case ATTACK_TARGET: {
                    Unit target = gs.getUnit(o.targetUnitId);
                    if (target != null && target.getPlayer() != player) {
                        attack(u, target);
                    } else {
                        // Auto-acquire next nearby enemy instead of going idle
                        int aggro = Math.max(8, u.getType().sightRadius + 4);
                        Unit next = findClosestEnemyWithin(u, player, pgs, aggro);
                        if (next != null) {
                            o.targetUnitId = next.getID();
                            attack(u, next);
                        } else {
                            o.stance = (u.getType().canAttack && !u.getType().canHarvest) ? Stance.GUARD : Stance.IDLE;
                            idle(u);
                        }
                    }
                    break;
                }
                case ATTACK_MOVE: {
                    int aggro = Math.max(6, u.getType().sightRadius + 3);
                    Unit enemy = findClosestEnemyWithin(u, player, pgs, aggro);
                    if (enemy != null) {
                        attack(u, enemy);
                    } else if (u.getX() == o.tx && u.getY() == o.ty) {
                        o.stance = Stance.GUARD;
                        idle(u);
                    } else {
                        move(u, o.tx, o.ty);
                    }
                    break;
                }
                case PATROL: {
                    int aggro = Math.max(6, u.getType().sightRadius + 3);
                    Unit enemy = findClosestEnemyWithin(u, player, pgs, aggro);
                    if (enemy != null) {
                        attack(u, enemy);
                    } else {
                        int lx = o.patrolForward ? o.tx : o.originX;
                        int ly = o.patrolForward ? o.ty : o.originY;
                        if (u.getX() == lx && u.getY() == ly) {
                            o.patrolForward = !o.patrolForward;
                            lx = o.patrolForward ? o.tx : o.originX;
                            ly = o.patrolForward ? o.ty : o.originY;
                        }
                        move(u, lx, ly);
                    }
                    break;
                }
                case HOLD: {
                    Unit inRange = findClosestEnemyInAttackRange(u, player, pgs);
                    if (inRange != null) {
                        attack(u, inRange);
                    } else {
                        idle(u);
                    }
                    break;
                }
                case GUARD: {
                    int guardRange = Math.max(u.getType().attackRange + 3, 4);
                    Unit threat = findClosestEnemyWithin(u, player, pgs, guardRange);
                    if (threat != null) {
                        attack(u, threat);
                    } else {
                        idle(u);
                    }
                    break;
                }
                case IDLE:
                default: {
                    AbstractAction aa = getAbstractAction(u);
                    if (aa == null || aa.completed(gs)) {
                        idle(u);
                    }
                    break;
                }
            }
        }

        PlayerAction pa = translateActions(player, gs);
        observeTelemetry(gs, pa, player);
        return pa;
    }

    private void applySpawnRallyOrDefault(Unit u, int player, GameState gs, PhysicalGameState pgs) {
        if (!u.getType().canMove) return;
        Unit producer = null;
        int bestD = Integer.MAX_VALUE;
        for (Unit b : pgs.getUnits()) {
            if (b.getPlayer() == player && !b.getType().canMove) {
                int d = Math.abs(b.getX() - u.getX()) + Math.abs(b.getY() - u.getY());
                if (d <= 2 && d < bestD && rallyPoints.containsKey(b.getID())) {
                    bestD = d;
                    producer = b;
                }
            }
        }
        if (producer != null) {
            RallyPoint rp = rallyPoints.get(producer.getID());
            if (u.getType().canHarvest && rp.targetUnitId >= 0) {
                Unit res = gs.getUnit(rp.targetUnitId);
                if (res == null) res = findNearestResource(u, pgs);
                if (res != null) {
                    UnitOrder o = new UnitOrder();
                    o.stance = Stance.HARVEST;
                    o.resourceId = res.getID();
                    o.baseId = producer.getType().isStockpile ? producer.getID() : findNearestBaseId(u, player, pgs);
                    orders.put(u.getID(), o);
                    return;
                }
            }
            UnitOrder o = new UnitOrder();
            o.stance = (u.getType().canAttack && !u.getType().canHarvest) ? Stance.ATTACK_MOVE : Stance.MOVE;
            o.tx = rp.x;
            o.ty = rp.y;
            orders.put(u.getID(), o);
            return;
        }

        UnitOrder o = new UnitOrder();
        o.stance = (u.getType().canAttack && !u.getType().canHarvest) ? Stance.GUARD : Stance.IDLE;
        orders.put(u.getID(), o);
    }

    private boolean hasFreeAdjacent(Unit b, GameState gs, PhysicalGameState pgs) {
        int x = b.getX(), y = b.getY();
        if (y > 0 && gs.free(x, y - 1)) return true;
        if (x < pgs.getWidth() - 1 && gs.free(x + 1, y)) return true;
        if (y < pgs.getHeight() - 1 && gs.free(x, y + 1)) return true;
        if (x > 0 && gs.free(x - 1, y)) return true;
        return false;
    }

    public Unit findNearestResource(Unit u, PhysicalGameState pgs) {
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

    public Unit findNearestBase(Unit u, int player, PhysicalGameState pgs) {
        Unit best = null;
        int bestD = Integer.MAX_VALUE;
        for (Unit u2 : pgs.getUnits()) {
            if (u2.getType().isStockpile && u2.getPlayer() == player) {
                int d = Math.abs(u2.getX() - u.getX()) + Math.abs(u2.getY() - u.getY());
                if (d < bestD) { bestD = d; best = u2; }
            }
        }
        return best;
    }

    private long findNearestBaseId(Unit u, int player, PhysicalGameState pgs) {
        Unit b = findNearestBase(u, player, pgs);
        return b != null ? b.getID() : -1L;
    }

    private Unit findClosestEnemyWithin(Unit u, int player, PhysicalGameState pgs, int maxManhattan) {
        Unit best = null;
        int bestD = Integer.MAX_VALUE;
        for (Unit u2 : pgs.getUnits()) {
            if (u2.getPlayer() >= 0 && u2.getPlayer() != player) {
                int d = Math.abs(u2.getX() - u.getX()) + Math.abs(u2.getY() - u.getY());
                if (d <= maxManhattan && d < bestD) {
                    bestD = d;
                    best = u2;
                }
            }
        }
        return best;
    }

    private Unit findClosestEnemyInAttackRange(Unit u, int player, PhysicalGameState pgs) {
        Unit best = null;
        double bestD = Double.MAX_VALUE;
        for (Unit u2 : pgs.getUnits()) {
            if (u2.getPlayer() >= 0 && u2.getPlayer() != player) {
                int dx = u2.getX() - u.getX();
                int dy = u2.getY() - u.getY();
                double d = Math.sqrt(dx * dx + dy * dy);
                if (d <= u.getAttackRange() && d < bestD) {
                    bestD = d;
                    best = u2;
                }
            }
        }
        return best;
    }

    // ────────────────────────────────────────────────────────────────
    //  Telemetry Collection & 20D Normalization
    // ────────────────────────────────────────────────────────────────

    private void observeTelemetry(GameState gs, PlayerAction pa0, int player) {
        PhysicalGameState pgs = gs.getPhysicalGameState();
        int cycle = gs.getTime();
        Player p0 = gs.getPlayer(player);
        int res = p0.getResources();
        if (res > peakResources) peakResources = res;
        resourceSampleSum += res;
        resourceSampleCount++;

        int nWorkers = 0, nArmy = 0;
        Unit myBase = null;
        for (Unit u : pgs.getUnits()) {
            if (u.getPlayer() == player) {
                String t = u.getType().name;
                if (t.equals("Worker")) nWorkers++;
                else if (t.equals("Base")) {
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

        int enemiesNearBase = 0;
        for (Unit u : pgs.getUnits()) {
            if (u.getPlayer() >= 0 && u.getPlayer() != player && u.getType().canAttack) {
                int d = Math.abs(u.getX() - bx) + Math.abs(u.getY() - by);
                if (d <= Math.max(6, pgs.getWidth() / 2)) {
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

        if (cycle < 180) {
            for (Unit u : pgs.getUnits()) {
                if (u.getPlayer() == player && u.getType().canHarvest) {
                    int d = Math.abs(u.getX() - bx) + Math.abs(u.getY() - by);
                    if (d > earlyScoutMaxDist) earlyScoutMaxDist = d;
                }
            }
        }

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
                    addEvent(cycle, "Trained Worker (#" + workersBuilt + ")");
                } else if (prod.equals("Barracks")) {
                    barracksBuilt++;
                    if (firstBarracksCycle < 0) {
                        firstBarracksCycle = cycle;
                        resourcesAtFirstBarracks = res;
                        addEvent(cycle, "Built 1st Barracks (res=" + res + ")");
                    } else if (secondBarracksCycle < 0) {
                        secondBarracksCycle = cycle;
                        addEvent(cycle, "Built 2nd Barracks");
                    }
                } else if (prod.equals("Base")) {
                    basesBuilt++;
                    if (secondBaseCycle < 0) {
                        secondBaseCycle = cycle;
                        addEvent(cycle, "Expanded: 2nd Base");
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
                    addEvent(cycle, "Trained " + prod);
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
                if (enemiesNearBase > 0 && distFromOwnBase <= Math.max(6, pgs.getWidth() / 2)) {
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

        if (respondedDefensivelyThisTick) defensiveResponses++;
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
            if (attackTargetsThisTick.size() == 1) focusedMultiTargetTicks++;
        }
    }

    private static double clamp01(double v) {
        return Math.round(Math.max(0.0, Math.min(1.0, v)) * 10000.0) / 10000.0;
    }

    public synchronized double[] extractVector20D(GameState gs) {
        int totalMil = lightBuilt + heavyBuilt + rangedBuilt;
        int mapW = Math.max(8, gs.getPhysicalGameState().getWidth());
        int cycles = Math.max(1, gs.getTime());

        double w0 = (barracksBuilt == 0)
            ? clamp01(Math.min(1.0, (workersBuilt + 1.0) / Math.max(2.0, workersBuilt + totalMil + 2.0)))
            : clamp01((postBarracksWorkersBuilt + 1.0) / Math.max(1.0, (postBarracksWorkersBuilt + 1.0) + postBarracksMilitaryBuilt * 2.0));
        double w1 = clamp01((Math.min(12, peakWorkers) - 1.0) / 11.0);
        double w2 = (secondBaseCycle >= 0)
            ? clamp01(0.15 + 0.25 * Math.min(1.0, secondBaseCycle / 1800.0))
            : clamp01(0.65 + 0.25 * Math.min(1.0, peakResources / 25.0));

        double w3 = totalMil > 0 ? clamp01((double) lightBuilt / totalMil) : 0.34;
        double w4 = totalMil > 0 ? clamp01((double) heavyBuilt / totalMil) : 0.33;
        double w5 = totalMil > 0 ? clamp01((double) rangedBuilt / totalMil) : 0.33;

        double w6;
        if (firstBarracksCycle >= 0) {
            int extra = Math.max(0, resourcesAtFirstBarracks - 5);
            w6 = clamp01(0.55 * Math.min(1.0, extra / 8.0) + 0.45 * Math.min(1.0, firstBarracksCycle / 800.0));
        } else {
            w6 = workerOffenseCycles > 0 ? 0.92 : 0.78;
        }

        double w7;
        if (firstAttackCycle >= 0) {
            double earliness = 1.0 - Math.min(1.0, firstAttackCycle / Math.max(600.0, cycles * 0.9));
            double freq = Math.min(1.0, totalAttackCommands / Math.max(4.0, cycles / 60.0));
            w7 = clamp01(0.60 * earliness + 0.40 * freq);
        } else {
            w7 = clamp01(0.15 + 0.20 * Math.min(1.0, totalAttackCommands / 10.0));
        }

        double w8 = (firstAttackCycle >= 0)
            ? clamp01((Math.min(6, Math.max(1, armyAtFirstAttack)) - 1.0) / 5.0)
            : 0.60;

        double defDistAvg = defenseDistCount > 0 ? (double) defenseDistSum / defenseDistCount : -1.0;
        double w9 = (defDistAvg >= 0)
            ? clamp01((Math.min(16.0, Math.max(2.0, defDistAvg)) - 2.0) / 14.0)
            : clamp01(Math.min(0.6, (mapW * 0.35 - 2.0) / 14.0));

        int labeledTargets = attacksOnEconomy + attacksOnMilitary;
        double w10 = labeledTargets > 0 ? clamp01((double) attacksOnMilitary / labeledTargets) : 0.50;
        double w11 = threatEpisodes > 0 ? clamp01((double) defensiveResponses / threatEpisodes)
            : (retreatCount > 0 ? clamp01(retreatHpRatioSum / retreatCount) : 0.50);

        double w12;
        if (rushThreatWorkersMax > 0) w12 = clamp01((double) rushCounterWorkersMax / rushThreatWorkersMax);
        else if (workerOffenseCycles > 0 && threatEpisodes > 0) w12 = 0.45;
        else w12 = 0.20;

        int distinctMil = (lightBuilt > 0 ? 1 : 0) + (heavyBuilt > 0 ? 1 : 0) + (rangedBuilt > 0 ? 1 : 0);
        double w13 = (distinctMil <= 1)
            ? (totalMil > 0 ? 0.12 : 0.25)
            : clamp01(0.35 * ((distinctMil - 1.0) / 2.0) + 0.65 * Math.min(1.0, techSwitchCount / 3.0));

        double w14 = labeledTargets > 0 ? clamp01((double) attacksOnEconomy / labeledTargets) : 0.45;
        double w15 = clamp01(earlyScoutMaxDist / Math.max(4.0, mapW * 0.65));

        double waveAvg = attackWaveCount > 0 ? (double) attackWaveSizeSum / attackWaveCount : 1.0;
        double w16 = totalAttackCommands > 0 ? clamp01((Math.max(1.0, waveAvg) - 1.0) / 3.0) : 0.50;

        double w17 = barracksBuilt >= 2 ? 0.82 : (barracksBuilt == 1 ? 0.22 : 0.10);
        int totalWorkerOps = workerOffenseCycles + workerHarvestCycles;
        double w18 = totalWorkerOps > 0 ? clamp01((double) workerOffenseCycles / totalWorkerOps) : 0.05;
        double w19 = multiTargetTicks > 0 ? clamp01((double) focusedMultiTargetTicks / multiTargetTicks) : 0.50;

        return new double[]{
            w0, w1, w2, w3, w4, w5, w6, w7, w8, w9,
            w10, w11, w12, w13, w14, w15, w16, w17, w18, w19
        };
    }

    public synchronized JsonObject toTelemetryJson(GameState gs) {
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
        obj.add("avg_resources", resourceSampleCount > 0 ? (double) resourceSampleSum / resourceSampleCount : 5.0);
        obj.add("retreat_count", retreatCount);
        obj.add("map_width", gs.getPhysicalGameState().getWidth());
        obj.add("map_height", gs.getPhysicalGameState().getHeight());
        obj.add("cycles_played", gs.getTime());

        JsonArray ev = new JsonArray();
        for (String s : recentEvents) ev.add(s);
        obj.add("events", ev);
        return obj;
    }
}
