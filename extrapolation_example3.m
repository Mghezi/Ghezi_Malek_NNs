rng('default')
x=linspace(0,1,100);
x = mapminmax(x,-1,1);
y= exp(2.*x).*sin(7.*x)+ 0.2 * randn(size(x));
plot(x,y,'r')
hold on
 x=x(15:85);
 y=y(15:85);
Xtrain=dlarray(x',"BC");
Ytrain=dlarray(y',"BC");

N=20;
layer=[featureInputLayer(1)

    % If we want to use typical neural network
       %fullyConnectedLayer(20)

    % If we want to use proposed neural network
       MyLayer(1,20,N,@(t) t)

       sigmoidLayer
       fullyConnectedLayer(1)
       ];
net = dlnetwork(layer);

Ir = 0.5;
MaxE=200;

options = trainingOptions('adam', ...
    'ExecutionEnvironment','cpu', ...
    'MaxEpochs',MaxE, ...
    'InitialLearnRate',Ir,...
    'LearnRateSchedule','none',...
    'GradientThreshold',1, ...
    Plots='training-progress');

[nettrain,tr]=trainnet(Xtrain,Ytrain,net,"mse",options);
trainError = tr.TrainingHistory.Loss(MaxE);
T=forward(nettrain,Xtrain);
plot(Xtrain,Ytrain,'g',Xtrain,T,'m')
     hold on
    x=linspace(0,1,100);
    x = mapminmax(x,-1,1);
    y= exp(2.*x).*sin(7.*x)+ 0.2 * randn(size(x));
     Xtrain=dlarray(x',"BC");
     Ytrain=dlarray(y',"BC");
    T=forward(nettrain,Xtrain);
     plot(Xtrain,T,'b')
    mse2 = mean((Ytrain - T).^2)



