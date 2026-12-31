%part 1: simulation
clear; clc; close all;

%x= random variable for probability for each artist
xtrue = [0.45, 0.17, 0.06, 0.02, 0.3]; %set the true probabilities (how favourable) for testing MH accuracy
N = 50; %total streams
counts = mnrnd(N,xtrue); %simulate a set of data

f = @(x) prod(x.^counts); %target function (unnormalised posterior) = multinomial likelihood kernel * uniform prior (=1)

% rng(1)
z= rand(1,5); %z dummy to make state
x0 = z/sum(z);%starting state


markov_chain = met_has(f,10000,x0);
burn_in = 100;

function x = met_has(f, N, x0) 
    % Create a matrix to store the Markov chain
    % Top row: index, bottom 4 rows: state values
    
    x = zeros(6, N);
    
    % Initial state set up in matrix
    x(1,1) = 1;
    x(2:6,1) = x0;    
    for k = 1:N-1
        % Set index of next state
        x(1,k+1) = k+1;
    
        % Generate proposed state from independent Uniform(0,1)
        z= rand(1,5); %z dummy to make state
        proposed_state = z/sum(z);
        proposed_state = proposed_state.';
    
        % Calculate acceptance probability
        acceptance_ratio = f(proposed_state) / f(x(2:6,k));
        alpha = min(1, acceptance_ratio);
    
        % Accept or reject the proposed state
        % Generated from a Uniform distribution
        random_draw = rand;
    
        if random_draw < alpha
            x(2:6,k+1) = proposed_state;
        else
            x(2:6,k+1) = x(2:6,k);
        end
    
    end
end


% Remove burn-in and extract sampled values
samples = markov_chain(2:6,burn_in+1:end);
sample_indices = markov_chain(1,burn_in+1:end);

% Plot traces with burn-in signified
figure(1)

% Full Markov chain
ax = gca;
ax.FontSize = 40;
hold on
for i = 2:6
    plot(markov_chain(1,:), markov_chain(i,:), "LineWidth", 1);
    % Calculate cumulative running average of the Markov chain
    running_average = cumsum(markov_chain(i,:)) ./ (1:length(markov_chain(i,:)));
    plot(running_average, "LineWidth",2.5)
    ylabel("Artist" + num2str(i)+ "Value of State", "FontSize",40)
end
%xlim([0,700])
xline(burn_in, "r", "LineWidth",4)
xlabel("Index of State", "FontSize", 40)

%legend("Trace of Values", "Cumulative Average", "Burn-in", "FontSize", 40, Location="best")
title("Trace of the First 700 State Values", "FontSize",42)
hold off

%%
% Trace with burn-in removed
%subplot(2, 1, 2)

%hold on
%plot(sample_indices, samples);
%plot(sample_indices, running_average(burn_in+1:end),'Color','Black', "LineWidth",1.5)
%xlim([0 10000])
%xlabel("Index of States")
%ylabel("Value of States")
%legend("Trace of Values", "Cumulative Average", "FontSize", 16,Location="northeast")
%title("A Trace of the Markov Chain's State Values with Burn-in Removed","FontSize", 16)
%hold off


% Figure 2: Compare sampled distribution with normalised target density
figure(2)
% Remove burn-in and extract sampled values
samples = markov_chain(2:6,burn_in+1:end);
sample_indices = markov_chain(1,burn_in+1:end);

% Plot histogram of samples after burn-in
histogram(samples,50,'Normalization','pdf');
hold on
ax = gca;
ax.FontSize = 40;
% Generate evenly spaced values over [0,1] to plot a smooth target density
x_values = linspace(0,1,10000);

% Calculate normalising constant and normalised target density
normalising_constant = integral(f,0,1);
normalised_density = f(x_values) / normalising_constant;

% Plot normalised target density
plot(x_values, normalised_density, "LineWidth",3)

% Format graph
xlim([0, 1])
ylim([0, 2.5])
xlabel("State Value", "FontSize", 40)
ylabel("Probability Density","FontSize", 40)
title({'Sample Histogram Compared With', 'Normalised Target Density'}, 'FontSize', 40)
legend('Sample Histogram', 'Normalised Target Density',"FontSize", 40, Location = "best")
hold off

