package bridge;

import ai.core.AI;
import ai.*;
import ai.abstraction.*;
import ai.abstraction.pathfinding.BFSPathFinding;
import gui.PhysicalGameStateJFrame;
import gui.PhysicalGameStatePanel;

import java.awt.event.WindowAdapter;
import java.awt.event.WindowEvent;
import java.util.concurrent.atomic.AtomicBoolean;
import rts.GameState;
import rts.PhysicalGameState;
import rts.PlayerAction;
import rts.units.UnitTypeTable;

/**
 * Visual Swing runner supporting EVOLVED:<w0;...;w19> for both P0 and P1,
 * as well as all named microRTS baseline bots.
 */
public class DualEvolvedVisualRunner {

    public static AI createAI(String arg, UnitTypeTable utt) {
        if (arg.startsWith("EVOLVED:")) {
            String weightsStr = arg.substring("EVOLVED:".length());
            String[] parts = weightsStr.split(";");
            double[] weights = new double[parts.length];
            for (int i = 0; i < parts.length; i++) {
                weights[i] = Double.parseDouble(parts[i].trim());
            }
            return new EvolvedBrainAI(utt, new BFSPathFinding(), weights);
        }
        switch (arg) {
            case "WorkerRush":
                return new WorkerRush(utt, new BFSPathFinding());
            case "LightRush":
                return new LightRush(utt, new BFSPathFinding());
            case "HeavyRush":
                return new HeavyRush(utt, new BFSPathFinding());
            case "RangedRush":
                return new RangedRush(utt, new BFSPathFinding());
            case "WorkerRushPlusPlus":
                return new WorkerRushPlusPlus(utt, new BFSPathFinding());
            case "LightDefense":
                return new LightDefense(utt, new BFSPathFinding());
            case "HeavyDefense":
                return new HeavyDefense(utt, new BFSPathFinding());
            case "RangedDefense":
                return new RangedDefense(utt, new BFSPathFinding());
            case "WorkerDefense":
                return new WorkerDefense(utt, new BFSPathFinding());
            case "EconomyRush":
                return new EconomyRush(utt, new BFSPathFinding());
            case "EconomyMilitaryRush":
                return new EconomyMilitaryRush(utt, new BFSPathFinding());
            case "RandomBiased":
                return new RandomBiasedAI();
            case "Random":
                return new RandomAI();
            case "Passive":
                return new PassiveAI();
            default:
                return new RandomBiasedAI();
        }
    }

    public static void main(String[] args) throws Exception {
        String ai1Arg = args.length > 0 ? args[0] : "WorkerRush";
        String ai2Arg = args.length > 1 ? args[1] : "LightRush";
        String mapPath = args.length > 2 ? args[2] : "maps/16x16/basesWorkers16x16.xml";
        int maxCycles = args.length > 3 ? Integer.parseInt(args[3]) : 6000;
        int period = args.length > 4 ? Integer.parseInt(args[4]) : 20;

        UnitTypeTable utt = new UnitTypeTable();
        PhysicalGameState pgs = PhysicalGameState.load(mapPath, utt);
        GameState gs = new GameState(pgs, utt);

        AI ai1 = createAI(ai1Arg, utt);
        AI ai2 = createAI(ai2Arg, utt);

        PhysicalGameStateJFrame w = PhysicalGameStatePanel.newVisualizer(
            gs, 680, 680, false, PhysicalGameStatePanel.COLORSCHEME_BLACK
        );
        w.setTitle("TD-CCEA Showdown Viewer — P0 (Blue) vs P1 (Red)");

        final AtomicBoolean closed = new AtomicBoolean(false);
        w.addWindowListener(new WindowAdapter() {
            @Override
            public void windowClosing(WindowEvent e) {
                closed.set(true);
            }
        });

        boolean gameover = false;
        long nextTimeToUpdate = System.currentTimeMillis() + period;
        do {
            if (closed.get()) break;
            if (System.currentTimeMillis() >= nextTimeToUpdate) {
                PlayerAction pa1 = ai1.getAction(0, gs);
                PlayerAction pa2 = ai2.getAction(1, gs);
                gs.issueSafe(pa1);
                gs.issueSafe(pa2);
                gameover = gs.cycle();
                w.repaint();
                nextTimeToUpdate += period;
            } else {
                Thread.sleep(2);
            }
        } while (!gameover && gs.getTime() < maxCycles && !closed.get());

        ai1.gameOver(gs.winner());
        ai2.gameOver(gs.winner());
        System.out.println("RESULT:" + gs.winner() + "," + gs.getTime());
        System.out.flush();
        if (!closed.get()) {
            Thread.sleep(2500);
            w.dispose();
        }
    }
}
