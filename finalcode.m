function mimo_ofdm_ldpc_sim()
    disp('Initializing 2x2 MIMO-OFDM LDPC Simulation with SER & BER...');
    
    if ~exist('Figures', 'dir')
        mkdir('Figures');
    end
    
    % --- System Parameters ---
    fftSize = 64;
    cpSize = 16;
    numDataSubcarriers = 54;
    dataSubcarrierIndices = [6:32, 34:60];
    
    M = 64; % 64-QAM
    bitsPerSym = log2(M); % 6 bits/symbol
    
    % LDPC Base Matrix (Rate 3/4)
    B = [
     16 17 22 24  9  3 14 -1  4  2  7 -1 26 -1  2 -1 21 -1  1  0 -1 -1 -1 -1;
     25 12 12  3  3 26  6 21 -1 15 22 -1 15 -1  4 -1 -1 16 -1  0  0 -1 -1 -1;
     25 18 26 16 22 23  9 -1  0 -1  4 -1  4 -1  8 23 11 -1 -1 -1  0  0 -1 -1;
      9  7  0  1 17 -1 -1  7  3 -1  3 23 -1 16 -1 -1 21 -1  0 -1 -1  0  0 -1;
     24  5 26  7  1 -1 -1 15 24 15 -1  8 -1 13 -1 13 -1 11 -1 -1 -1 -1  0  0;
      2  2 19 14 24  1 15 19 -1 21 -1  2 -1 24 -1  3 -1  2  1 -1 -1 -1 -1  0
    ];
    Z = 27;
    [rowsB, colsB] = size(B);
    H = zeros(rowsB * Z, colsB * Z);
    for i = 1:rowsB
        for j = 1:colsB
            val = B(i,j);
            if val == -1
                H((i-1)*Z+1:i*Z, (j-1)*Z+1:j*Z) = zeros(Z, Z);
            else
                H((i-1)*Z+1:i*Z, (j-1)*Z+1:j*Z) = circshift(eye(Z), [0, val]);
            end
        end
    end
    H = sparse(logical(H));
    
    n = 648; 
    k = 486; 
    
    cfgEncoder = ldpcEncoderConfig(H);
    cfgDecoder = ldpcDecoderConfig(H);
    
    channelTaps = 4;
    pdp = exp(-(0:channelTaps-1)/2); 
    pdp = pdp / sum(pdp);
    
    % Dải SNR
    snrDbRange = 0:4:36; 
    maxPackets = 10000;     
    minErrors = 500;       
    
    % Khởi tạo mảng lưu kết quả BER và SER
    berCoded = zeros(size(snrDbRange));
    serCoded = zeros(size(snrDbRange));
    berUncoded = zeros(size(snrDbRange));
    serUncoded = zeros(size(snrDbRange));
    
    for s_idx = 1:length(snrDbRange)
        snrDb = snrDbRange(s_idx);
        snr = 10^(snrDb / 10);
        N0 = 1 / snr; 
        
        errorsBitsCoded = 0; errorsSymsCoded = 0;
        errorsBitsUncoded = 0; errorsSymsUncoded = 0;
        
        bitsCodedSim = 0; symsCodedSim = 0;
        bitsUncodedSim = 0; symsUncodedSim = 0;
        
        for p = 1:maxPackets
            % --- TRANSMITTER ---
            msgBits = randi([0 1], k, 1);
            codeword = ldpcEncode(msgBits, cfgEncoder);
            qamSymbols = qammod(codeword, M, 'InputType', 'bit', 'UnitAveragePower', true);
            
            stream1 = qamSymbols(1:numDataSubcarriers);
            stream2 = qamSymbols(numDataSubcarriers+1:end);
            
            X1 = zeros(fftSize, 1); X2 = zeros(fftSize, 1);
            X1(dataSubcarrierIndices) = stream1;
            X2(dataSubcarrierIndices) = stream2;
            
            x1 = ifft(X1) * sqrt(fftSize);
            x2 = ifft(X2) * sqrt(fftSize);
            x_cp1 = [x1(end-cpSize+1:end); x1];
            x_cp2 = [x2(end-cpSize+1:end); x2];
            
            % --- CHANNEL ---
            h11 = (randn(channelTaps, 1) + 1i*randn(channelTaps, 1)) / sqrt(2) .* sqrt(pdp.');
            h12 = (randn(channelTaps, 1) + 1i*randn(channelTaps, 1)) / sqrt(2) .* sqrt(pdp.');
            h21 = (randn(channelTaps, 1) + 1i*randn(channelTaps, 1)) / sqrt(2) .* sqrt(pdp.');
            h22 = (randn(channelTaps, 1) + 1i*randn(channelTaps, 1)) / sqrt(2) .* sqrt(pdp.');
            
            y_cp1_clean = conv(x_cp1, h11) + conv(x_cp2, h12);
            y_cp2_clean = conv(x_cp1, h21) + conv(x_cp2, h22);
            
            noise1 = sqrt(N0/2) * (randn(size(y_cp1_clean)) + 1i*randn(size(y_cp1_clean)));
            noise2 = sqrt(N0/2) * (randn(size(y_cp2_clean)) + 1i*randn(size(y_cp2_clean)));
            y_cp1 = y_cp1_clean + noise1;
            y_cp2 = y_cp2_clean + noise2;
            
            % --- RECEIVER ---
            y1 = y_cp1(cpSize+1 : cpSize+fftSize);
            y2 = y_cp2(cpSize+1 : cpSize+fftSize);
            
            Y1 = fft(y1) / sqrt(fftSize);
            Y2 = fft(y2) / sqrt(fftSize);
            
            H11 = fft(h11, fftSize); H12 = fft(h12, fftSize);
            H21 = fft(h21, fftSize); H22 = fft(h22, fftSize);
            
            a = H11(dataSubcarrierIndices); b = H12(dataSubcarrierIndices);
            c = H21(dataSubcarrierIndices); d = H22(dataSubcarrierIndices);
            
            detH = a .* d - b .* c;
            invH11 = d ./ detH; invH12 = -b ./ detH;
            invH21 = -c ./ detH; invH22 = a ./ detH;
            
            Y1_data = Y1(dataSubcarrierIndices);
            Y2_data = Y2(dataSubcarrierIndices);
            
            detectedStream1 = invH11 .* Y1_data + invH12 .* Y2_data;
            detectedStream2 = invH21 .* Y1_data + invH22 .* Y2_data;
            
            varStream1 = N0 * (abs(invH11).^2 + abs(invH12).^2);
            varStream2 = N0 * (abs(invH21).^2 + abs(invH22).^2);
            
            rxSymbols = [detectedStream1; detectedStream2].';
            rxNoiseVars = [varStream1; varStream2].';
            
            % --- DEMOD & DECODE ---
            % 1. Uncoded Path (Trực tiếp từ ZF)
            uncodedRxBits_mat = qamdemod(rxSymbols, M, 'UnitAveragePower', true, 'OutputType', 'bit');
            uncodedRxBits = uncodedRxBits_mat(:);
            
            errBitsUncoded = (uncodedRxBits ~= codeword);
            errorsBitsUncoded = errorsBitsUncoded + sum(errBitsUncoded);
            % Nhóm 6 bit thành 1 symbol: Nếu cột nào có bất kỳ bit lỗi nào (any) thì tính 1 symbol lỗi
            errorsSymsUncoded = errorsSymsUncoded + sum(any(reshape(errBitsUncoded, bitsPerSym, []), 1));
            
            bitsUncodedSim = bitsUncodedSim + n;
            symsUncodedSim = symsUncodedSim + n/bitsPerSym;
            
            % 2. Coded Path (Qua LDPC)
            llr_mat = qamdemod(rxSymbols, M, 'UnitAveragePower', true, ...
                'OutputType', 'llr', 'NoiseVariance', rxNoiseVars);
            llr = llr_mat(:);
            decodedBits = ldpcDecode(llr, cfgDecoder, 30);
            
            errBitsCoded = (decodedBits ~= msgBits);
            errorsBitsCoded = errorsBitsCoded + sum(errBitsCoded);
            % Tương tự, thông điệp gốc có k bit, cứ 6 bit là 1 symbol 64-QAM
            errorsSymsCoded = errorsSymsCoded + sum(any(reshape(errBitsCoded, bitsPerSym, []), 1));
            
            bitsCodedSim = bitsCodedSim + k;
            symsCodedSim = symsCodedSim + k/bitsPerSym;
            
            % Dừng sớm nếu cả BER lỗi đã đủ lớn
            if errorsBitsCoded >= minErrors && errorsBitsUncoded >= minErrors
                break;
            end
        end
        
        berCoded(s_idx) = errorsBitsCoded / bitsCodedSim;
        serCoded(s_idx) = errorsSymsCoded / symsCodedSim;
        
        berUncoded(s_idx) = errorsBitsUncoded / bitsUncodedSim;
        serUncoded(s_idx) = errorsSymsUncoded / symsUncodedSim;
        
        fprintf('SNR = %2d dB | Uncoded: BER=%8.6f, SER=%8.6f | LDPC: BER=%8.6f, SER=%8.6f\n', ...
            snrDb, berUncoded(s_idx), serUncoded(s_idx), berCoded(s_idx), serCoded(s_idx));
    end
    
    % ==========================================
    % PLOTTING
    % ==========================================
    colorBER = [0, 0.4470, 0.7410]; % Xanh dương
    colorSER = [0.8500, 0.3250, 0.0980]; % Cam
    
    % --- FIGURE 1: Hệ thống KHÔNG mã hóa (Uncoded) ---
    fig1 = figure; 
    fig1.Position = [100, 100, 600, 450]; 
    fig1.Color = 'w'; 
    
    semilogy(snrDbRange, berUncoded, '-o', 'Color', colorBER, 'LineWidth', 1.5, 'MarkerSize', 6, 'MarkerFaceColor', colorBER);
    hold on;
    semilogy(snrDbRange, serUncoded, '-s', 'Color', colorSER, 'LineWidth', 1.5, 'MarkerSize', 6, 'MarkerFaceColor', colorSER);
    
    ax1 = gca; ax1.FontSize = 11; ax1.FontName = 'Helvetica'; ax1.Box = 'on'; ax1.LineWidth = 1;
    grid on; grid minor; ax1.GridAlpha = 0.3; ax1.MinorGridAlpha = 0.15;
    
    xlabel('SNR (dB)', 'FontSize', 12, 'FontWeight', 'bold');
    ylabel('Error Rate', 'FontSize', 12, 'FontWeight', 'bold');
    title('Uncoded 64-QAM ZF: BER vs SER', 'FontSize', 14, 'FontWeight', 'bold');
    lgd1 = legend('BER (Bit Error Rate)', 'SER (Symbol Error Rate)', 'Location', 'southwest');
    lgd1.FontSize = 11; lgd1.EdgeColor = 'none'; lgd1.Color = 'none'; 
    xlim([snrDbRange(1), snrDbRange(end)]); ylim([1e-6, 1]); hold off;
    
    % --- FIGURE 2: Hệ thống CÓ mã hóa (LDPC Coded) ---
    fig2 = figure; 
    fig2.Position = [720, 100, 600, 450]; % Đặt lệch sang phải một chút để không đè lên hình 1
    fig2.Color = 'w'; 
    
    semilogy(snrDbRange, berCoded, '-o', 'Color', colorBER, 'LineWidth', 1.5, 'MarkerSize', 6, 'MarkerFaceColor', colorBER);
    hold on;
    semilogy(snrDbRange, serCoded, '-s', 'Color', colorSER, 'LineWidth', 1.5, 'MarkerSize', 6, 'MarkerFaceColor', colorSER);
    
    ax2 = gca; ax2.FontSize = 11; ax2.FontName = 'Helvetica'; ax2.Box = 'on'; ax2.LineWidth = 1;
    grid on; grid minor; ax2.GridAlpha = 0.3; ax2.MinorGridAlpha = 0.15;
    
    xlabel('SNR (dB)', 'FontSize', 12, 'FontWeight', 'bold');
    ylabel('Error Rate', 'FontSize', 12, 'FontWeight', 'bold');
    title('LDPC-Coded 64-QAM ZF: BER vs SER', 'FontSize', 14, 'FontWeight', 'bold');
    lgd2 = legend('BER (Bit Error Rate)', 'SER (Symbol Error Rate)', 'Location', 'southwest');
    lgd2.FontSize = 11; lgd2.EdgeColor = 'none'; lgd2.Color = 'none'; 
    xlim([snrDbRange(1), snrDbRange(end)]); ylim([1e-6, 1]); hold off;
    
end