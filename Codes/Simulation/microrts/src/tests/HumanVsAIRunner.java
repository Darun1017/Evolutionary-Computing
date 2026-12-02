package tests;

import ai.core.AI;
import com.eclipsesource.json.JsonArray;
import com.eclipsesource.json.JsonObject;
import gui.HumanRTSController;
import gui.HumanRTSFrame;
import java.awt.event.WindowAdapter;
import java.awt.event.WindowEvent;
import java.io.BufferedReader;
import java.io.InputStreamReader;
import java.util.concurrent.atomic.AtomicBoolean;
import rts.GameState;
import rts.PhysicalGameState;
import rts.PlayerAction;
import rts.units.UnitTypeTable;

/**
 * Interactive Human vs AI Visual Runner for Tab 2 & PLAY_VISUAL_GAME.py.
 * Supports Pause, Speed presets, Play Again, and Finish & Export 20D Strategy JSON.
 */
public class HumanVsAIRunner {

    public static void runMatch(String opponentSpec, String mapPath, int maxCycles, int initialPeriodMs, boolean jsonStdout) throws Exception {
        UnitTypeTable utt = new UnitTypeTable();
        String oppLabel = opponentSpec.startsWith("EVOLVED:") ? "EvolvedBrainAI" : opponentSpec;

        PhysicalGameState pgs = PhysicalGameState.load(mapPath, utt);
        GameState gs = new GameState(pgs, utt);
        HumanRTSController humanCtrl = new HumanRTSController();
        AI ai2 = EvolvedBatchGameRunner.createAI(opponentSpec);

        final AtomicBoolean exportRequested = new AtomicBoolean(false);
        final AtomicBoolean playAgainRequested = new AtomicBoolean(false);
        final AtomicBoolean windowClosed = new AtomicBoolean(false);

        final HumanRTSFrame[] frameRef = new HumanRTSFrame[1];
        frameRef[0] = new HumanRTSFrame(gs, humanCtrl, oppLabel, new HumanRTSFrame.MatchCallbacks() {
            @Override
            public void onPlayAgain() {
                playAgainRequested.set(true);
            }

            @Override
            public void onFinishAndExport() {
                exportRequested.set(true);
            }
        });
        frameRef[0].setSpeed(initialPeriodMs);
        frameRef[0].addWindowListener(new WindowAdapter() {
            @Override
            public void windowClosing(WindowEvent e) {
                windowClosed.set(true);
                exportRequested.set(true);
            }
        });

        // Optional stdin listener so FastAPI backend can stop/finish cleanly
        Thread stdinThread = new Thread(() -> {
            try (BufferedReader br = new BufferedReader(new InputStreamReader(System.in))) {
                String line;
                while ((line = br.readLine()) != null) {
                    String up = line.trim().toUpperCase();
                    if (up.equals("FINISH") || up.equals("EXIT")) {
                        exportRequested.set(true);
                        break;
                    }
                }
            } catch (Exception ignored) {
            }
        });
        stdinThread.setDaemon(true);
        stdinThread.start();

        if (jsonStdout) {
            System.out.println("HUMAN_READY");
            System.out.flush();
        }

        while (!exportRequested.get()) {
            playAgainRequested.set(false);
            boolean gameover = false;
            boolean modalShown = false;
            long nextUpdate = System.currentTimeMillis() + frameRef[0].getPeriodMs();
            int lastTickEmit = -1;

            while (!exportRequested.get() && !playAgainRequested.get()) {
                if (gameover || gs.getTime() >= maxCycles) {
                    if (!modalShown) {
                        humanCtrl.gameOver(gs.winner());
                        ai2.gameOver(gs.winner());
                        frameRef[0].showGameOver(gs.winner(), gs.getTime());
                        modalShown = true;
                    }
                    Thread.sleep(30);
                    continue;
                }

                boolean shouldTick = false;
                if (frameRef[0].isPaused()) {
                    if (frameRef[0].consumeStepToken()) {
                        shouldTick = true;
                    }
                } else {
                    long now = System.currentTimeMillis();
                    if (now >= nextUpdate) {
                        shouldTick = true;
                        nextUpdate = now + frameRef[0].getPeriodMs();
                    }
                }

                if (shouldTick) {
                    PlayerAction pa1 = humanCtrl.getAction(0, gs);
                    PlayerAction pa2 = ai2.getAction(1, gs);
                    gs.issueSafe(pa1);
                    gs.issueSafe(pa2);
                    gameover = gs.cycle();
                    frameRef[0].refreshHud();

                    if (jsonStdout && (gs.getTime() - lastTickEmit >= 20 || gameover)) {
                        JsonObject tick = new JsonObject();
                        tick.add("cycle", gs.getTime());
                        tick.add("p0_res", gs.getPlayer(0).getResources());
                        tick.add("workers", humanCtrl.workersBuilt);
                        tick.add("barracks", humanCtrl.barracksBuilt);
                        tick.add("light", humanCtrl.lightBuilt);
                        tick.add("heavy", humanCtrl.heavyBuilt);
                        tick.add("ranged", humanCtrl.rangedBuilt);
                        System.out.println("HUMAN_TICK:" + tick.toString());
                        System.out.flush();
                        lastTickEmit = gs.getTime();
                    }
                } else {
                    Thread.sleep(8);
                }
            }

            if (playAgainRequested.get() && !exportRequested.get()) {
                pgs = PhysicalGameState.load(mapPath, utt);
                gs = new GameState(pgs, utt);
                humanCtrl = new HumanRTSController();
                ai2 = EvolvedBatchGameRunner.createAI(opponentSpec);
                frameRef[0].resetForNewMatch(gs, humanCtrl);
            }
        }

        double[] theta = humanCtrl.extractVector20D(gs);
        JsonObject out = new JsonObject();
        out.add("winner", gs.winner());
        out.add("cycles", gs.getTime());
        out.add("opponent", oppLabel);
        out.add("map", mapPath);

        JsonArray vecArr = new JsonArray();
        for (double v : theta) vecArr.add(v);
        out.add("theta_human", vecArr);
        out.add("telemetry", humanCtrl.toTelemetryJson(gs));

        if (jsonStdout) {
            System.out.println("HUMAN_STRATEGY_JSON:" + out.toString());
        } else {
            System.out.println("Game Over. Winner: " + gs.winner() + " | Cycles: " + gs.getTime());
            System.out.println("Extracted 20D Strategy: " + vecArr.toString());
        }
        System.out.flush();

        if (!windowClosed.get()) {
            frameRef[0].dispose();
        }
    }

    public static void main(String[] args) throws Exception {
        String opponent = args.length > 0 ? args[0] : "LightRush";
        String mapPath = args.length > 1 ? args[1] : "maps/16x16/basesWorkers16x16.xml";
        int maxCycles = args.length > 2 ? Integer.parseInt(args[2]) : 8000;
        int periodMs = args.length > 3 ? Integer.parseInt(args[3]) : 100;
        boolean jsonStdout = false;
        for (String a : args) {
            if (a.equals("--json-stdout")) jsonStdout = true;
        }
        runMatch(opponent, mapPath, maxCycles, periodMs, jsonStdout);
    }
}
