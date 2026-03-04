package kadai2025;

import javax.swing.*;
import java.awt.*;
import java.awt.image.BufferedImage;
import java.io.File;
import java.io.IOException;
import javax.imageio.ImageIO;

import ai.onnxruntime.OrtException;

public class ImageApp extends JFrame {

    private JTextField pathField;
    private JLabel originalLabel;
    private JLabel resultLabel;

    private BufferedImage originalImage;
    private BufferedImage processedImage;

    // モデルは一度だけ生成
    private YoloV8CatDetector detector;

    public ImageApp() {
        setTitle("猫以外ぼかし画像加工ツール");
        setSize(1000, 650);
        setDefaultCloseOperation(JFrame.EXIT_ON_CLOSE);
        setLocationRelativeTo(null);

        try {
            detector = new YoloV8CatDetector("yolov8n.onnx");
        } catch (OrtException e) {
            JOptionPane.showMessageDialog(this,
                    "モデル読み込み失敗",
                    "エラー",
                    JOptionPane.ERROR_MESSAGE);
        }

        initUI();
    }

    private void initUI() {

        // ===== 上部 =====
        JPanel topPanel = new JPanel(new BorderLayout());

        pathField = new JTextField();
        JButton browseButton = new JButton("ファイル参照");
        browseButton.addActionListener(e -> chooseFile());

        topPanel.add(pathField, BorderLayout.CENTER);
        topPanel.add(browseButton, BorderLayout.EAST);

        // ===== 中央（画像エリア）=====
        JPanel imagePanel = new JPanel(new GridBagLayout());
        // GridBagConstraints:各コンポーネントの配置位置、サイズ、余白（制約）を細かく指定するためのクラス
        GridBagConstraints gbc = new GridBagConstraints();

        gbc.insets = new Insets(0, 40, 0, 40);
        gbc.gridy = 0;
        gbc.anchor = GridBagConstraints.CENTER;

        originalLabel = new JLabel();
        resultLabel = new JLabel();

        // サイズ固定（レイアウト崩れ防止）
        originalLabel.setPreferredSize(new Dimension(400, 400));
        resultLabel.setPreferredSize(new Dimension(400, 400));

        JButton convertButton = new JButton("変換");
        convertButton.addActionListener(e -> convertImage());

        gbc.gridx = 0;
        imagePanel.add(originalLabel, gbc);

        gbc.gridx = 1;
        imagePanel.add(convertButton, gbc);

        gbc.gridx = 2;
        imagePanel.add(resultLabel, gbc);

        // ===== 下部 =====
        JButton saveButton = new JButton("保存");
        saveButton.addActionListener(e -> saveImage());

        JPanel bottomPanel = new JPanel();
        bottomPanel.add(saveButton);

        // ===== 全体レイアウト =====
        setLayout(new BorderLayout(10, 10));
        add(topPanel, BorderLayout.NORTH);
        add(imagePanel, BorderLayout.CENTER);
        add(bottomPanel, BorderLayout.SOUTH);
    }

    // ファイル選択
    private void chooseFile() {

        JFileChooser chooser = new JFileChooser();
        int result = chooser.showOpenDialog(this);

        if (result != JFileChooser.APPROVE_OPTION) return;

        File file = chooser.getSelectedFile();
        pathField.setText(file.getAbsolutePath());

        try {
            originalImage = ImageIO.read(file);
            if (originalImage == null) return;

            BufferedImage resized = resizeImageWidthFixed(originalImage, 400);
            originalLabel.setIcon(new ImageIcon(resized));

            resultLabel.setIcon(null);
            processedImage = null;

        } catch (IOException e) {
            e.printStackTrace();
        }
    }

    // 変換処理
    private void convertImage() {

        if (originalImage == null || detector == null) return;

        try {
            CatDetectionResult result = detector.detect(originalImage);
            processedImage = ImageBlurProcessor.blurExceptCat(originalImage, result);

            BufferedImage resized = resizeImageWidthFixed(processedImage, 400);
            resultLabel.setIcon(new ImageIcon(resized));

        } catch (OrtException e) {
            JOptionPane.showMessageDialog(this,
                    "推論エラー",
                    "エラー",
                    JOptionPane.ERROR_MESSAGE);
        }
    }

    private void saveImage() {

        if (processedImage == null) return;

        JFileChooser chooser = new JFileChooser();
        int result = chooser.showSaveDialog(this);

        if (result != JFileChooser.APPROVE_OPTION) return;

        File file = chooser.getSelectedFile();
        String path = file.getAbsolutePath();

        if (!path.toLowerCase().endsWith(".png")) {
            file = new File(path + ".png");
        }

        try {
            ImageIO.write(processedImage, "png", file);
            JOptionPane.showMessageDialog(this, "保存しました！");
        } catch (IOException e) {
            e.printStackTrace();
        }
    }

    private BufferedImage resizeImageWidthFixed(BufferedImage original, int fixedWidth) {

        int originalWidth = original.getWidth();
        int originalHeight = original.getHeight();

        double ratio = (double) fixedWidth / originalWidth;

        int newWidth = fixedWidth;
        int newHeight = (int) (originalHeight * ratio);

        Image tmp = original.getScaledInstance(newWidth, newHeight, Image.SCALE_SMOOTH);

        BufferedImage resized = new BufferedImage(newWidth, newHeight, BufferedImage.TYPE_INT_RGB);

        Graphics2D g2d = resized.createGraphics();
        g2d.drawImage(tmp, 0, 0, null);
        g2d.dispose();

        return resized;
    }

    public static void main(String[] args) {
        SwingUtilities.invokeLater(() -> {
            new ImageApp().setVisible(true);
        });
    }
}
