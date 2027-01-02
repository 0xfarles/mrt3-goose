package com.mrt3.guide;

import com.formdev.flatlaf.FlatDarkLaf;
import javax.sound.sampled.*;
import javax.swing.*;
import java.awt.*;
import java.awt.event.*;
import java.util.concurrent.CountDownLatch;
import java.util.function.Supplier;

/** Device selection and transport shared by the two standalone auditions. */
final class GuideOutput {
    interface Source {
        JPanel view();
        void starting();
        int fill(byte[] buffer, int frames, boolean stopping);
        void refresh(long playedFrames);
        void stopped();
    }

    static void show(Supplier<Source> factory) throws Exception {
        CountDownLatch closed = new CountDownLatch(1);
        SwingUtilities.invokeAndWait(() -> {
            FlatDarkLaf.setup();
            new Standalone(factory.get(), closed).open();
        });
        closed.await();
    }

    private record Device(Mixer.Info info) {
        @Override public String toString() { return info == null ? "System default" : info.getName(); }
    }

    private static final class Standalone {
        final Source audio;
        final CountDownLatch closed;
        final JButton play = new JButton("Play");
        final JComboBox<Device> devices = new JComboBox<>();
        final JFrame frame = new JFrame("Guide Lab · Local audition");
        final Timer meter = new Timer(33, e -> refresh());
        volatile boolean playing, closing;
        volatile SourceDataLine line;

        Standalone(Source audio, CountDownLatch closed) {
            this.audio = audio;
            this.closed = closed;
        }

        void open() {
            devices.addItem(new Device(null));
            for (Mixer.Info info : AudioSystem.getMixerInfo()) {
                if (AudioSystem.getMixer(info).isLineSupported(
                        new DataLine.Info(SourceDataLine.class, GuideMixer.FORMAT))) {
                    devices.addItem(new Device(info));
                }
            }
            JPanel transport = new JPanel(new BorderLayout(8, 8));
            transport.setBorder(BorderFactory.createEmptyBorder(0, 24, 20, 24));
            transport.add(new JLabel("Output"), BorderLayout.WEST);
            transport.add(devices, BorderLayout.CENTER);
            transport.add(play, BorderLayout.EAST);
            play.addActionListener(e -> {
                play.setEnabled(false);
                if (playing) {
                    playing = false;
                    return;
                }
                Device choice = (Device) devices.getSelectedItem();
                devices.setEnabled(false);
                play.setText("Stop");
                playing = true;
                audio.starting();
                Thread.ofPlatform().name("guide-output").start(() -> stream(choice));
            });
            frame.add(audio.view(), BorderLayout.CENTER);
            frame.add(transport, BorderLayout.SOUTH);
            frame.setDefaultCloseOperation(WindowConstants.DISPOSE_ON_CLOSE);
            frame.addWindowListener(new WindowAdapter() {
                @Override public void windowClosed(WindowEvent e) {
                    closing = true;
                    playing = false;
                    meter.stop();
                    if (line == null && play.isEnabled()) closed.countDown();
                }
            });
            frame.pack();
            frame.setMinimumSize(frame.getSize());
            frame.setLocationByPlatform(true);
            frame.setVisible(true);
            meter.start();
        }

        void refresh() {
            SourceDataLine current = line;
            if (current != null && playing) {
                audio.refresh(current.getLongFramePosition());
            }
        }

        void stream(Device choice) {
            try (SourceDataLine out = choice.info() == null
                    ? AudioSystem.getSourceDataLine(GuideMixer.FORMAT)
                    : AudioSystem.getSourceDataLine(GuideMixer.FORMAT, choice.info())) {
                out.open(GuideMixer.FORMAT, 4096 * 4);
                line = out;
                out.start();
                SwingUtilities.invokeLater(() -> play.setEnabled(true));
                byte[] buf = new byte[256 * 4];
                // Piano trim reaches 2x, so allow 50 ms for its slew to reach zero.
                int tail = 10;
                while (playing || tail-- > 0) {
                    if (audio.fill(buf, 256, !playing) > 0) {
                        throw new IllegalStateException("Mix clipped. Lower levels.");
                    }
                    for (int off = 0; off < buf.length;) {
                        int written = out.write(buf, off, buf.length - off);
                        if (written <= 0) throw new IllegalStateException("Output stopped");
                        off += written;
                    }
                }
                out.drain();
            } catch (Exception ex) {
                SwingUtilities.invokeLater(() -> {
                    if (!closing) JOptionPane.showMessageDialog(frame, ex.toString(),
                            "Audio output", JOptionPane.ERROR_MESSAGE);
                });
            } finally {
                line = null;
                SwingUtilities.invokeLater(() -> {
                    playing = false;
                    play.setText("Play");
                    play.setEnabled(true);
                    devices.setEnabled(true);
                    audio.stopped();
                    if (closing) closed.countDown();
                });
            }
        }
    }
}
